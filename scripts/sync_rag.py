"""Standalone CLI entrypoint for syncing RSamachar articles to pgvector via external cron.

Usage:
    python -m scripts.sync_rag
"""

import asyncio
import json

from app.rag.scheduler import RagSyncScheduler


async def main() -> None:
    scheduler = RagSyncScheduler()
    result = await scheduler.run_once(trigger="cli_cron")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
