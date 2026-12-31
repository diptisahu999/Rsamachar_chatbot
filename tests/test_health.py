import pytest
from httpx import ASGITransport, AsyncClient
from app.api.dependencies import get_db
from app.main import app


@pytest.mark.asyncio
async def test_health_endpoint_with_mocked_db(monkeypatch):
    async def fake_db():
        yield None

    async def fake_health() -> bool:
        return True

    app.dependency_overrides[get_db] = fake_db
    monkeypatch.setattr("app.api.routes.health.check_database_health", fake_health)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}
