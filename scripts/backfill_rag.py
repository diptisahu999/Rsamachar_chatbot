"""Resumable paginated backfill CLI to index all published MySQL articles into pgvector.

Usage:
    # Test first 20 articles
    python -m scripts.backfill_rag --batch-size 10 --max-articles 20

    # Full archive backfill (all 5,424+ published articles; safe to Ctrl+C and re-run)
    python -m scripts.backfill_rag --batch-size 50
"""

from __future__ import annotations

import argparse
import asyncio
import time

from app.core.config import get_settings
from app.database.connection import AsyncSessionLocal
from app.rag.db_sync import sync_records_to_pgvector
from app.rag.mysql_source import count_published_mysql_articles, fetch_mysql_source_records


async def run_backfill(*, batch_size: int, start_offset: int, max_articles: int) -> None:
    settings = get_settings()
    total_available = await count_published_mysql_articles(settings=settings)
    target_total = min(total_available - start_offset, max_articles) if max_articles > 0 else max(0, total_available - start_offset)
    print(f"Published MySQL articles: {total_available} | start_offset={start_offset} | target={target_total} | batch_size={batch_size}")

    offset = start_offset
    processed = 0
    totals = {"inserted": 0, "updated": 0, "skipped": 0, "chunks_written": 0}
    t_start = time.perf_counter()

    while processed < target_total:
        take = min(batch_size, target_total - processed)
        t_batch = time.perf_counter()
        records = await fetch_mysql_source_records(settings=settings, limit=take, offset=offset)
        if not records:
            break

        async with AsyncSessionLocal() as session:
            stats = await sync_records_to_pgvector(session=session, records=records)

        for k in totals:
            totals[k] += stats.get(k, 0)
        offset += len(records)
        processed += len(records)
        elapsed = time.perf_counter() - t_start
        rate = processed / elapsed if elapsed > 0 else 0
        eta_min = ((target_total - processed) / rate / 60) if rate > 0 else 0
        print(
            f"[{processed}/{target_total}] offset={offset} | batch={time.perf_counter() - t_batch:.1f}s | "
            f"+{stats['inserted']} ins, ~{stats['updated']} upd, ={stats['skipped']} skip, "
            f"{stats['chunks_written']} chunks | ETA={eta_min:.1f}m"
        )

    print(f"DONE in {time.perf_counter() - t_start:.1f}s | totals={totals}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill published MySQL articles into pgvector.")
    parser.add_argument("--batch-size", type=int, default=50, help="Articles per batch (default: 50).")
    parser.add_argument("--offset", type=int, default=0, help="Starting offset (default: 0).")
    parser.add_argument("--max-articles", type=int, default=0, help="Cap total articles (0 = all).")
    args = parser.parse_args()
    asyncio.run(
        run_backfill(
            batch_size=max(1, min(args.batch_size, 200)),
            start_offset=max(0, args.offset),
            max_articles=max(0, args.max_articles),
        )
    )


if __name__ == "__main__":
    main()
