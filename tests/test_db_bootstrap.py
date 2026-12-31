import pytest

from app.database.bootstrap import (
    _quote_ident,
    bootstrap_database,
    ensure_database_exists,
    ensure_pgvector_extension,
    parse_database_url,
)
from scripts.init_db import _compose_env


class _FakeConn:
    def __init__(self, *, exists: int | None = None):
        self.exists = exists
        self.executed: list[str] = []
        self.closed = False

    async def fetchval(self, query: str, *args):
        self.executed.append(query)
        return self.exists

    async def execute(self, query: str):
        self.executed.append(query)

    async def close(self):
        self.closed = True


def test_parse_and_quote_identifier():
    url = parse_database_url("postgresql+asyncpg://postgres:1234@localhost:5433/rsamachar_db")
    assert url.database == "rsamachar_db"
    assert url.port == 5433
    assert _quote_ident('my"db') == '"my""db"'


def test_compose_env_uses_database_url_values():
    env = _compose_env("postgresql+asyncpg://kartikey:secret@localhost:5433/news_db")
    assert env["POSTGRES_USER"] == "kartikey"
    assert env["POSTGRES_PASSWORD"] == "secret"
    assert env["POSTGRES_DB"] == "news_db"
    assert env["POSTGRES_PORT"] == "5433"


@pytest.mark.asyncio
async def test_ensure_database_exists_creates_when_missing(monkeypatch):
    fake_conn = _FakeConn(exists=None)

    async def fake_connect(**kwargs):
        return fake_conn

    monkeypatch.setattr("app.database.bootstrap.asyncpg.connect", fake_connect)
    created = await ensure_database_exists("postgresql+asyncpg://postgres:1234@localhost:5433/rsamachar_db")

    assert created is True
    assert fake_conn.closed is True
    assert any('CREATE DATABASE "rsamachar_db"' in sql for sql in fake_conn.executed)


@pytest.mark.asyncio
async def test_bootstrap_database_enables_pgvector(monkeypatch):
    connections: list[_FakeConn] = []

    async def fake_connect(**kwargs):
        conn = _FakeConn(exists=1)
        connections.append(conn)
        return conn

    monkeypatch.setattr("app.database.bootstrap.asyncpg.connect", fake_connect)
    result = await bootstrap_database("postgresql+asyncpg://postgres:1234@localhost:5433/rsamachar_db")

    assert result["created"] is False
    assert result["pgvector_enabled"] is True
    assert len(connections) == 2
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in connections[1].executed


@pytest.mark.asyncio
async def test_ensure_pgvector_extension_executes_statement(monkeypatch):
    fake_conn = _FakeConn()

    async def fake_connect(**kwargs):
        return fake_conn

    monkeypatch.setattr("app.database.bootstrap.asyncpg.connect", fake_connect)
    await ensure_pgvector_extension("postgresql+asyncpg://postgres:1234@localhost:5433/rsamachar_db")
    assert fake_conn.executed == ["CREATE EXTENSION IF NOT EXISTS vector;"]
    assert fake_conn.closed is True
