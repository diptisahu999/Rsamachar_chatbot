"""Read-only async MySQL source fetcher for syncing `lv_rsamachar` articles into pgvector."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

from app.agent.media import extract_videos_from_article, format_relative_time
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.rag.db_sync import SourceRecord
from app.tools.api_tools import _extract_clean_text

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PUBLIC_ARTICLE_BASE = "https://rsamachar.com"
_IST = timezone(timedelta(hours=5, minutes=30))


def _to_ist_date_str(raw: Any) -> str | None:
    """Convert a datetime/ISO value into an IST `YYYY-MM-DD` date string."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, datetime):
        dt = raw
    else:
        try:
            dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_IST)
    return dt.astimezone(_IST).strftime("%Y-%m-%d")


def _validate_identifier(name: str, label: str) -> str:
    """Allow only safe SQL identifiers (table/column names) to prevent injection."""
    clean = (name or "").strip()
    if not _IDENTIFIER_RE.match(clean):
        raise ValueError(f"Invalid SQL identifier for {label}: '{name}'")
    return clean


def build_mysql_select_query(
    cfg: Settings,
    *,
    limit: int,
    offset: int = 0,
    updated_since: datetime | None = None,
) -> tuple[str, tuple[Any, ...]]:
    """Build a parameterized read-only SELECT query joining categories, states, and cities."""
    table = _validate_identifier(cfg.source_mysql_table, "SOURCE_MYSQL_TABLE")
    id_col = _validate_identifier(cfg.source_mysql_id_col, "SOURCE_MYSQL_ID_COL")
    title_col = _validate_identifier(cfg.source_mysql_title_col, "SOURCE_MYSQL_TITLE_COL")
    body_col = _validate_identifier(cfg.source_mysql_body_col, "SOURCE_MYSQL_BODY_COL")

    # Optimized query for the standard RSamachar Laravel `articles` schema
    if table == "articles" and id_col == "id" and title_col == "title":
        sql = (
            "SELECT a.id AS _id, a.title AS _title, a.sub_title AS _sub_title, "
            "a.brief_description AS _brief, a.description AS _body, a.slug AS _slug, "
            "a.thumbnail AS _thumbnail, a.image AS _image, a.video_url AS _video_url, "
            "a.state AS _state_id, a.city AS _city_id, "
            "s.name AS _state_name, s.slug AS _state_slug, "
            "ct.name AS _city_name, ct.slug AS _city_slug, "
            "a.is_breaking AS _is_breaking, a.is_live_blog AS _is_live_blog, "
            "a.live_status AS _live_status, a.published_at AS _published_at, "
            "a.updated_at AS _updated_at, "
            "c.name AS _category_name, c.slug AS _category_slug "
            "FROM `articles` a "
            "LEFT JOIN `categories` c ON c.id = a.category_id "
            "LEFT JOIN `states` s ON s.id = a.state "
            "LEFT JOIN `cities` ct ON ct.id = a.city "
            "WHERE a.status = 'publish'"
        )
        params: list[Any] = []
        if updated_since is not None:
            sql += " AND a.updated_at > %s ORDER BY a.updated_at ASC"
            params.append(updated_since)
        else:
            sql += " ORDER BY COALESCE(a.published_at, a.updated_at) DESC"
        sql += " LIMIT %s"
        params.append(max(1, min(limit, 500)))
        if offset > 0:
            sql += " OFFSET %s"
            params.append(int(offset))
        return sql, tuple(params)

    # Generic fallback for custom table/column mappings
    select_cols = [
        f"`{id_col}` AS _id",
        f"`{title_col}` AS _title",
        f"`{body_col}` AS _body",
    ]
    optional_map = {
        "_url": cfg.source_mysql_url_col,
        "_thumbnail": cfg.source_mysql_thumbnail_col,
        "_category_name": cfg.source_mysql_category_col,
        "_published_at": cfg.source_mysql_published_col,
        "_updated_at": cfg.source_mysql_updated_col,
    }
    for alias, col_name in optional_map.items():
        if col_name and col_name.strip():
            safe_col = _validate_identifier(col_name, alias)
            select_cols.append(f"`{safe_col}` AS {alias}")

    sql = f"SELECT {', '.join(select_cols)} FROM `{table}`"
    params = []

    if updated_since is not None and cfg.source_mysql_updated_col.strip():
        upd_col = _validate_identifier(cfg.source_mysql_updated_col, "SOURCE_MYSQL_UPDATED_COL")
        sql += f" WHERE `{upd_col}` > %s ORDER BY `{upd_col}` ASC"
        params.append(updated_since)
    elif cfg.source_mysql_updated_col.strip():
        upd_col = _validate_identifier(cfg.source_mysql_updated_col, "SOURCE_MYSQL_UPDATED_COL")
        sql += f" ORDER BY `{upd_col}` DESC"
    elif cfg.source_mysql_published_col.strip():
        pub_col = _validate_identifier(cfg.source_mysql_published_col, "SOURCE_MYSQL_PUBLISHED_COL")
        sql += f" ORDER BY `{pub_col}` DESC"
    else:
        sql += f" ORDER BY `{id_col}` DESC"

    sql += " LIMIT %s"
    params.append(max(1, min(limit, 500)))
    return sql, tuple(params)


async def count_published_mysql_articles(*, settings: Settings | None = None) -> int:
    """Return total published article count in the configured MySQL source table."""
    cfg = settings or get_settings()
    import aiomysql

    table = _validate_identifier(cfg.source_mysql_table, "SOURCE_MYSQL_TABLE")
    conn = await aiomysql.connect(
        host=cfg.source_mysql_host,
        port=cfg.source_mysql_port,
        user=cfg.source_mysql_user,
        password=cfg.source_mysql_password,
        db=cfg.source_mysql_database,
        charset="utf8mb4",
        autocommit=True,
        connect_timeout=10,
    )
    try:
        async with conn.cursor() as cursor:
            if table == "articles":
                await cursor.execute("SELECT COUNT(*) FROM `articles` WHERE status = 'publish'")
            else:
                await cursor.execute(f"SELECT COUNT(*) FROM `{table}`")
            row = await cursor.fetchone()
            return int(row[0]) if row else 0
    finally:
        conn.close()


async def fetch_mysql_source_records(
    *,
    settings: Settings | None = None,
    limit: int | None = None,
    offset: int = 0,
    updated_since: datetime | None = None,
) -> list[SourceRecord]:
    """Pull published articles from read-only MySQL and convert to `SourceRecord` items."""
    cfg = settings or get_settings()
    if not (cfg.source_mysql_host and cfg.source_mysql_user and cfg.source_mysql_database):
        raise AppError(
            "Missing SOURCE_MYSQL_HOST, SOURCE_MYSQL_USER, or SOURCE_MYSQL_DATABASE in .env.",
            status_code=500,
            code="MYSQL_SOURCE_NOT_CONFIGURED",
        )

    try:
        import aiomysql
    except ImportError as exc:
        raise AppError(
            "MySQL driver 'aiomysql' is not installed. Run: pip install aiomysql",
            status_code=500,
            code="MYSQL_DRIVER_MISSING",
        ) from exc

    batch_size = limit or cfg.rag_sync_batch_size
    sql, params = build_mysql_select_query(
        cfg, limit=batch_size, offset=offset, updated_since=updated_since
    )

    conn = await aiomysql.connect(
        host=cfg.source_mysql_host,
        port=cfg.source_mysql_port,
        user=cfg.source_mysql_user,
        password=cfg.source_mysql_password,
        db=cfg.source_mysql_database,
        charset="utf8mb4",
        autocommit=True,
        connect_timeout=10,
    )
    try:
        async with conn.cursor(aiomysql.DictCursor) as cursor:
            await cursor.execute(sql, params)
            rows = await cursor.fetchall()
    finally:
        conn.close()

    records: list[SourceRecord] = []
    for row in rows:
        raw_id = row.get("_id")
        title = str(row.get("_title") or "").strip()
        raw_body = str(row.get("_body") or "")
        brief = str(row.get("_brief") or "")
        if raw_id is None or not title:
            continue

        clean_body = _extract_clean_text(brief or raw_body, max_chars=4000) or title
        if brief and raw_body:
            full_clean = _extract_clean_text(raw_body, max_chars=4000)
            if full_clean and full_clean != clean_body:
                clean_body = f"{clean_body}\n\n{full_clean}"[:4000]

        cat_name = str(row.get("_category_name") or "").strip() or "समाचार"
        cat_slug = str(row.get("_category_slug") or "").strip() or "news"
        slug = str(row.get("_slug") or "").strip()
        full_url = str(row.get("_url") or "").strip()
        if not full_url and slug:
            full_url = f"{_PUBLIC_ARTICLE_BASE}/{cat_slug}/news/{slug}"

        pub_val = row.get("_published_at") or row.get("_updated_at")
        pub_str = pub_val.isoformat() if isinstance(pub_val, datetime) else (str(pub_val).strip() if pub_val else None)
        upd_val = row.get("_updated_at")
        upd_str = upd_val.isoformat() if isinstance(upd_val, datetime) else (str(upd_val).strip() if upd_val else None)
        thumb = row.get("_thumbnail") or row.get("_image")

        videos = extract_videos_from_article(
            {
                "title": title,
                "description": raw_body,
                "video_url": row.get("_video_url"),
                "thumbnail_url": thumb,
                "published_at": pub_str,
            },
            source="RSamachar",
            published_at=pub_str,
        )

        records.append(
            SourceRecord(
                source_table=cfg.source_mysql_table,
                source_record_id=str(raw_id),
                title=title,
                body=clean_body,
                tenant_id=cfg.rag_default_tenant_id,
                access_level="tenant",
                metadata={
                    "category_name": cat_name,
                    "category_slug": cat_slug,
                    "full_url": full_url,
                    "thumbnail_url": thumb,
                    "image_url": row.get("_image"),
                    "state_name": row.get("_state_name"),
                    "state_slug": row.get("_state_slug"),
                    "city_name": row.get("_city_name"),
                    "city_slug": row.get("_city_slug"),
                    "is_breaking": str(row.get("_is_breaking", "")).lower() in {"1", "true", "yes"},
                    "is_live_blog": bool(row.get("_is_live_blog", False)),
                    "live_status": row.get("_live_status"),
                    "published_at": pub_str,
                    "published_date": _to_ist_date_str(pub_val),
                    "published_label": format_relative_time(pub_str),
                    "source_updated_at": upd_str,
                    "videos": videos,
                },
            )
        )
    return records
