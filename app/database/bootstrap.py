"""Database and pgvector extension bootstrap helpers."""

from __future__ import annotations

from typing import Any

import asyncpg
from sqlalchemy.engine import URL, make_url


def parse_database_url(database_url: str) -> URL:
    """Parse a SQLAlchemy database URL into its components."""
    url = make_url(database_url)
    if not url.database:
        raise ValueError("DATABASE_URL must include a database name.")
    return url


def _quote_ident(identifier: str) -> str:
    """Validate and double-quote a PostgreSQL identifier safely."""
    cleaned = identifier.strip()
    if not cleaned:
        raise ValueError("Database identifier must not be empty.")
    return '"' + cleaned.replace('"', '""') + '"'


async def _connect_maintenance_db(url: URL) -> asyncpg.Connection:
    """Connect to the PostgreSQL maintenance database (postgres, then template1)."""
    common_kwargs: dict[str, Any] = {
        "user": url.username or "postgres",
        "password": url.password or "",
        "host": url.host or "localhost",
        "port": url.port or 5432,
    }
    try:
        return await asyncpg.connect(database="postgres", **common_kwargs)
    except asyncpg.InvalidCatalogNameError:
        return await asyncpg.connect(database="template1", **common_kwargs)


async def ensure_database_exists(database_url: str) -> bool:
    """Create the target PostgreSQL database if it does not already exist.

    Returns True if the database was created, or False if it already existed.
    """
    url = parse_database_url(database_url)
    target_db = url.database
    assert target_db is not None

    conn = await _connect_maintenance_db(url)
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1",
            target_db,
        )
        if exists:
            return False
        await conn.execute(f"CREATE DATABASE {_quote_ident(target_db)}")
        return True
    finally:
        await conn.close()


async def ensure_pgvector_extension(database_url: str) -> None:
    """Enable the pgvector extension in the target PostgreSQL database."""
    url = parse_database_url(database_url)
    conn = await asyncpg.connect(
        user=url.username or "postgres",
        password=url.password or "",
        host=url.host or "localhost",
        port=url.port or 5432,
        database=url.database,
    )
    try:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    finally:
        await conn.close()


async def bootstrap_database(database_url: str) -> dict[str, Any]:
    """Ensure the target database exists and has the pgvector extension enabled."""
    url = parse_database_url(database_url)
    created = await ensure_database_exists(database_url)
    await ensure_pgvector_extension(database_url)
    return {
        "database": url.database,
        "host": url.host or "localhost",
        "port": url.port or 5432,
        "created": created,
        "pgvector_enabled": True,
    }
