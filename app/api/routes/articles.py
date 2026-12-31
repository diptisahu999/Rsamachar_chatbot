"""Read-only feed endpoints powering the newsroom sidebar, ticker, and category strip."""

from __future__ import annotations

from collections import Counter
from typing import Any

from fastapi import APIRouter, Query

from app.services.api_client import RSAMACHAR_SEARCH_API_NAME, build_default_api_client
from app.tools.api_tools import normalize_rsamachar_articles

router = APIRouter(prefix="/api/v1", tags=["articles"])


async def _fetch_feed_articles(
    *,
    limit: int = 5,
    offset: int = 0,
    search: str | None = None,
    tenant_id: str = "rsamachar-prod",
) -> tuple[list[dict[str, Any]], bool]:
    """Fetch normalized articles from the configured RSamachar API without crashing if offline."""
    client = build_default_api_client()
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if search and search.strip():
        params["search"] = search.strip()
    try:
        res = await client.call(RSAMACHAR_SEARCH_API_NAME, tenant_id=tenant_id, query_params=params)
        return normalize_rsamachar_articles(res.get("data")), True
    except Exception:
        return [], False


@router.get("/articles")
async def list_articles(
    category: str | None = Query(default=None),
    breaking: bool = Query(default=False),
    live: bool = Query(default=False),
    search: str | None = Query(default=None),
    limit: int = Query(default=12, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    """List normalized RSamachar articles filtered by category, breaking, live, or search."""
    articles, _ok = await _fetch_feed_articles(limit=max(limit, 30), offset=offset, search=search)
    filtered = [
        a
        for a in articles
        if (not category or str(a.get("category_slug", "")).lower() == category.lower())
        and (not breaking or a.get("is_breaking"))
        and (not live or a.get("is_live_blog"))
    ]
    return filtered[:limit]


@router.get("/categories")
async def list_categories() -> list[dict[str, Any]]:
    """Return article categories with counts derived from the latest feed batch."""
    articles, _ok = await _fetch_feed_articles(limit=50, offset=0)
    counts: Counter[tuple[str, str]] = Counter()
    for art in articles:
        name = str(art.get("category_name") or "समाचार")
        slug = str(art.get("category_slug") or "news")
        counts[(name, slug)] += 1
    return [{"name": name, "slug": slug, "count": count} for (name, slug), count in counts.most_common()]


@router.post("/refresh")
async def refresh_articles() -> dict[str, Any]:
    """Probe the live RSamachar feed and report current reachability and article count."""
    articles, ok = await _fetch_feed_articles(limit=20, offset=0)
    return {"status": "ok" if ok else "unreachable", "article_count": len(articles)}
