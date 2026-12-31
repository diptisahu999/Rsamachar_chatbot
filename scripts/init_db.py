"""Bootstrap PostgreSQL database, pgvector extension, and Alembic schema.

Usage:
    # Start Docker pgvector container, create DB/extension, and run migrations:
    python -m scripts.init_db --docker

    # Ensure DB + pgvector exist on an already-running PostgreSQL server and migrate:
    python -m scripts.init_db
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import time
from pathlib import Path

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig

from app.core.config import get_settings
from app.database.bootstrap import (
    _connect_maintenance_db,
    bootstrap_database,
    parse_database_url,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def _compose_env(database_url: str) -> dict[str, str]:
    """Build environment variables for docker-compose from DATABASE_URL."""
    url = parse_database_url(database_url)
    env = os.environ.copy()
    env.setdefault("POSTGRES_USER", url.username or "postgres")
    env.setdefault("POSTGRES_PASSWORD", url.password or "")
    env.setdefault("POSTGRES_DB", url.database or "rsamachar_db")
    env.setdefault("POSTGRES_PORT", str(url.port or 5433))
    return env


def start_docker_postgres(database_url: str) -> None:
    """Start the pgvector PostgreSQL container using Docker Compose."""
    env = _compose_env(database_url)
    compose_file = ROOT_DIR / "docker-compose.yml"
    commands = [
        ["docker", "compose", "-f", str(compose_file), "up", "-d", "postgres"],
        ["docker-compose", "-f", str(compose_file), "up", "-d", "postgres"],
    ]
    last_error: Exception | None = None
    for cmd in commands:
        try:
            result = subprocess.run(cmd, cwd=ROOT_DIR, env=env, capture_output=True, text=True)
            if result.returncode == 0:
                if result.stdout.strip():
                    print(result.stdout.strip())
                return
            last_error = RuntimeError(result.stderr.strip() or result.stdout.strip())
        except FileNotFoundError as exc:
            last_error = exc

    raise RuntimeError(
        "Failed to start Docker pgvector container. Ensure Docker Desktop is running. "
        f"Details: {last_error}"
    )


async def wait_for_postgres(database_url: str, timeout_seconds: float = 60.0) -> None:
    """Poll PostgreSQL until it accepts connections or timeout expires."""
    url = parse_database_url(database_url)
    deadline = time.monotonic() + timeout_seconds
    last_exc: Exception | None = None

    while time.monotonic() < deadline:
        try:
            conn = await _connect_maintenance_db(url)
            await conn.close()
            return
        except Exception as exc:
            last_exc = exc
            await asyncio.sleep(1.5)

    raise TimeoutError(
        f"Timed out after {timeout_seconds:.0f}s waiting for PostgreSQL at "
        f"{url.host or 'localhost'}:{url.port or 5432}. Last error: {last_exc}"
    )


def run_alembic_upgrade() -> None:
    """Run Alembic migrations up to head."""
    cfg = AlembicConfig(str(ROOT_DIR / "alembic.ini"))
    alembic_command.upgrade(cfg, "head")


async def async_main(*, use_docker: bool, docker_timeout: float) -> None:
    settings = get_settings()
    if use_docker:
        print("Starting pgvector PostgreSQL container via Docker...")
        start_docker_postgres(settings.database_url)
        print("Waiting for PostgreSQL to become ready...")
        await wait_for_postgres(settings.database_url, timeout_seconds=docker_timeout)

    info = await bootstrap_database(settings.database_url)
    status = "created" if info["created"] else "already existed"
    print(
        f"Database '{info['database']}' ({info['host']}:{info['port']}) {status}; "
        "pgvector extension enabled."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize Docker pgvector PostgreSQL database and run Alembic migrations."
    )
    parser.add_argument(
        "--docker",
        action="store_true",
        help="Start the Docker pgvector container before bootstrapping the database.",
    )
    parser.add_argument(
        "--docker-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for Docker PostgreSQL readiness (default: 60).",
    )
    parser.add_argument(
        "--no-migrate",
        action="store_true",
        help="Skip running 'alembic upgrade head' after creating DB and pgvector.",
    )
    args = parser.parse_args()

    asyncio.run(async_main(use_docker=args.docker, docker_timeout=args.docker_timeout))
    if not args.no_migrate:
        print("Running Alembic migrations (upgrade head)...")
        run_alembic_upgrade()
        print("Database initialization complete.")


if __name__ == "__main__":
    main()
