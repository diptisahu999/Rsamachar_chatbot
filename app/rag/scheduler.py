"""Dynamic background cron scheduler for syncing RSamachar articles into pgvector."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.database.connection import AsyncSessionLocal
from app.database.models import Document
from app.rag.db_sync import SourceRecord, sync_records_to_pgvector
from app.rag.mysql_source import fetch_mysql_source_records
from app.services.api_client import RSAMACHAR_SEARCH_API_NAME, build_default_api_client
from app.tools.api_tools import normalize_rsamachar_articles

logger = logging.getLogger(__name__)
_MAX_INCREMENTAL_BATCHES = 10


def _parse_watermark(raw: str | None) -> datetime | None:
    """Parse a stored ISO timestamp watermark, returning None if missing or invalid."""
    if not raw or not isinstance(raw, str):
        return None
    clean = raw.strip()
    if not clean:
        return None
    if clean.endswith("Z"):
        clean = clean[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(clean)
    except ValueError:
        return None


def _is_newer_dt(candidate: datetime, baseline: datetime) -> bool:
    """Compare two datetimes safely even if one is naive and the other timezone-aware."""
    a = candidate.replace(tzinfo=None) if candidate.tzinfo is not None and baseline.tzinfo is None else candidate
    b = baseline.replace(tzinfo=None) if baseline.tzinfo is not None and candidate.tzinfo is None else baseline
    return a > b


def _max_record_updated_at(records: list[SourceRecord]) -> datetime | None:
    """Return the latest `source_updated_at` (or `published_at` fallback) in a batch."""
    best: datetime | None = None
    for rec in records:
        meta = rec.metadata or {}
        dt = _parse_watermark(meta.get("source_updated_at")) or _parse_watermark(meta.get("published_at"))
        if dt is None:
            continue
        if best is None or _is_newer_dt(dt, best):
            best = dt
    return best


async def get_mysql_sync_watermark(
    *,
    session: AsyncSession,
    tenant_id: str,
    source_table: str,
) -> datetime | None:
    """Load the latest synced MySQL timestamp from Postgres so cron survives restarts."""
    for meta_key in ("source_updated_at", "published_at"):
        stmt = select(func.max(Document.metadata_json[meta_key].astext)).where(
            Document.tenant_id == tenant_id,
            Document.source_type == "db_record",
            Document.metadata_json["source_table"].astext == source_table,
        )
        raw = (await session.execute(stmt)).scalar_one_or_none()
        parsed = _parse_watermark(raw)
        if parsed is not None:
            return parsed
    return None


async def fetch_rsamachar_source_records(
    *,
    settings: Settings | None = None,
    limit: int | None = None,
) -> list[SourceRecord]:
    """Fetch articles from the configured RSamachar API and map them to `SourceRecord` rows."""
    cfg = settings or get_settings()
    client = build_default_api_client(cfg)
    batch_size = max(1, min(limit or cfg.rag_sync_batch_size, 100))

    res = await client.call(
        RSAMACHAR_SEARCH_API_NAME,
        tenant_id=cfg.rag_default_tenant_id,
        query_params={"limit": batch_size, "offset": 0},
    )
    articles = normalize_rsamachar_articles(res.get("data"))
    records: list[SourceRecord] = []
    for art in articles:
        art_id = art.get("id")
        title = str(art.get("title") or "").strip()
        body = str(art.get("content") or art.get("summary") or "").strip()
        if art_id is None or not title:
            continue
        records.append(
            SourceRecord(
                source_table="rsamachar_articles",
                source_record_id=str(art_id),
                title=title,
                body=body or title,
                tenant_id=cfg.rag_default_tenant_id,
                access_level="tenant",
                metadata={
                    "category_name": art.get("category_name"),
                    "category_slug": art.get("category_slug"),
                    "full_url": art.get("full_url"),
                    "thumbnail_url": art.get("thumbnail_url"),
                    "image_url": art.get("image_url"),
                    "is_breaking": bool(art.get("is_breaking", False)),
                    "is_live_blog": bool(art.get("is_live_blog", False)),
                    "live_status": art.get("live_status"),
                    "published_at": art.get("published_at"),
                    "published_label": art.get("published_label"),
                    "videos": art.get("videos") or [],
                },
            )
        )
    return records


class RagSyncScheduler:
    """In-process async cron loop with runtime-adjustable interval (minutes)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._interval_minutes: int = max(1, int(self._settings.rag_sync_interval_minutes))
        self._task: asyncio.Task[None] | None = None
        self._wake_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._run_lock = asyncio.Lock()

        self._last_run_at: datetime | None = None
        self._next_run_at: datetime | None = None
        self._last_status: str = "idle"
        self._last_stats: dict[str, int] = {}
        self._last_error: str | None = None
        self._last_trigger: str | None = None
        self._last_watermark: str | None = None

    @property
    def interval_minutes(self) -> int:
        return self._interval_minutes

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def status(self) -> dict[str, Any]:
        """Return safe observability state for `GET /api/v1/rag/status`."""
        return {
            "rag_enabled": self._settings.rag_enabled,
            "sync_enabled": self._settings.rag_sync_enabled,
            "source_type": self._settings.rag_source_type,
            "scheduler_running": self.is_running,
            "sync_in_progress": self._run_lock.locked(),
            "interval_minutes": self._interval_minutes,
            "last_trigger": self._last_trigger,
            "last_status": self._last_status,
            "last_stats": self._last_stats,
            "last_error": self._last_error,
            "last_watermark": self._last_watermark,
            "last_run_at": self._last_run_at.isoformat() if self._last_run_at else None,
            "next_run_at": self._next_run_at.isoformat() if self._next_run_at else None,
        }

    def update_interval(self, interval_minutes: int) -> dict[str, Any]:
        """Dynamically change the sync interval (in minutes) without restarting the server."""
        if interval_minutes < 1 or interval_minutes > 1440:
            raise ValueError("interval_minutes must be between 1 and 1440 (24 hours).")
        self._interval_minutes = int(interval_minutes)
        if self.is_running:
            self._next_run_at = datetime.now(timezone.utc) + timedelta(minutes=self._interval_minutes)
            self._wake_event.set()
        return self.status()

    async def run_once(self, *, trigger: str = "manual") -> dict[str, Any]:
        """Execute a single sync pass (guarded so overlapping runs never collide)."""
        if self._run_lock.locked():
            return {**self.status(), "skipped": True, "reason": "sync_already_in_progress"}

        async with self._run_lock:
            self._last_trigger = trigger
            self._last_status = "running"
            self._last_run_at = datetime.now(timezone.utc)
            try:
                source_type = self._settings.rag_source_type.lower().strip()
                if source_type == "mysql":
                    totals = {"inserted": 0, "updated": 0, "skipped": 0, "chunks_written": 0}
                    async with AsyncSessionLocal() as session:
                        watermark = await get_mysql_sync_watermark(
                            session=session,
                            tenant_id=self._settings.rag_default_tenant_id,
                            source_table=self._settings.source_mysql_table,
                        )

                    batch_size = max(1, min(self._settings.rag_sync_batch_size, 500))
                    any_records = False
                    for _ in range(_MAX_INCREMENTAL_BATCHES):
                        # Subtract 1s so same-second MySQL updates are never missed; content_hash skips duplicates
                        query_since = (watermark - timedelta(seconds=1)) if watermark is not None else None
                        records = await fetch_mysql_source_records(
                            settings=self._settings,
                            limit=batch_size,
                            updated_since=query_since,
                        )
                        if not records:
                            break
                        any_records = True
                        async with AsyncSessionLocal() as session:
                            stats = await sync_records_to_pgvector(session=session, records=records)
                        for k in totals:
                            totals[k] += stats.get(k, 0)

                        prev_watermark = watermark
                        batch_max = _max_record_updated_at(records)
                        if batch_max is not None:
                            watermark = batch_max

                        # Initial run (no watermark) fetches once; incremental runs loop until caught up
                        if prev_watermark is None or len(records) < batch_size:
                            break
                        if batch_max is None or not _is_newer_dt(batch_max, prev_watermark):
                            break

                    self._last_watermark = watermark.isoformat() if watermark is not None else self._last_watermark
                    self._last_stats = totals
                    self._last_status = "ok" if any_records else "empty"
                    self._last_error = None
                    if any_records:
                        logger.info("RAG MySQL sync completed (%s, watermark=%s): %s", trigger, self._last_watermark, totals)
                else:
                    records = await fetch_rsamachar_source_records(settings=self._settings)
                    if not records:
                        self._last_stats = {"inserted": 0, "updated": 0, "skipped": 0, "chunks_written": 0}
                        self._last_status = "empty"
                        self._last_error = None
                    else:
                        async with AsyncSessionLocal() as session:
                            stats = await sync_records_to_pgvector(session=session, records=records)
                        self._last_stats = stats
                        self._last_status = "ok"
                        self._last_error = None
                        logger.info("RAG sync completed (%s): %s", trigger, stats)
            except Exception as exc:
                self._last_status = "error"
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("RAG sync failed (%s): %s", trigger, self._last_error)

            self._next_run_at = datetime.now(timezone.utc) + timedelta(minutes=self._interval_minutes)
            return self.status()

    async def _loop(self) -> None:
        """Periodically run sync every `self._interval_minutes` until stopped."""
        while not self._stop_event.is_set():
            await self.run_once(trigger="cron")
            if self._stop_event.is_set():
                break
            self._wake_event.clear()
            timeout_seconds = self._interval_minutes * 60
            self._next_run_at = datetime.now(timezone.utc) + timedelta(seconds=timeout_seconds)
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=timeout_seconds)
            except asyncio.TimeoutError:
                continue

    def start(self) -> None:
        """Start the background sync task if not already running."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._wake_event.clear()
        self._task = asyncio.create_task(self._loop(), name="rag_sync_scheduler")
        logger.info("RAG sync scheduler started (interval=%d min)", self._interval_minutes)

    async def stop(self) -> None:
        """Gracefully stop the background sync task on application shutdown."""
        if not self.is_running:
            return
        self._stop_event.set()
        self._wake_event.set()
        assert self._task is not None
        try:
            await asyncio.wait_for(self._task, timeout=5.0)
        except asyncio.TimeoutError:
            self._task.cancel()
        self._task = None


rag_scheduler = RagSyncScheduler()
