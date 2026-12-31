"""Unit tests for Tavily SearchService normalization, disabled state, and node wiring."""

import pytest

from app.agent.nodes import web_search_node
from app.core.exceptions import ExternalServiceError
from app.services.search_service import SearchService


@pytest.mark.asyncio
async def test_search_service_disabled_without_api_key():
    service = SearchService(api_key="")
    assert service.is_enabled is False

    with pytest.raises(ExternalServiceError):
        await service.search("latest news in India")


def test_normalize_results_filters_empty_entries_and_preserves_urls():
    raw = {
        "results": [
            {
                "title": "Sample Headline",
                "url": "https://example.com/news/1",
                "content": "Verified snippet content.",
                "score": 0.91,
                "published_date": "2026-12-26",
            },
            {"title": "Missing URL", "url": "", "content": "Should be skipped"},
        ]
    }
    normalized = SearchService._normalize_results(raw)

    assert len(normalized) == 1
    assert normalized[0].title == "Sample Headline"
    assert normalized[0].url == "https://example.com/news/1"
    assert normalized[0].published_date == "2026-12-26"


@pytest.mark.asyncio
async def test_web_search_node_records_error_when_disabled():
    service = SearchService(api_key="")
    state = {"query": "global cricket score", "executed_sources": [], "tool_errors": []}
    update = await web_search_node(state, search_service=service)

    assert update["source_results"]["web_search"]["status"] == "disabled"
    assert "web_search" in update["executed_sources"]
    assert update["tool_errors"][0]["code"] == "SEARCH_DISABLED"


@pytest.mark.asyncio
async def test_search_service_circuit_breaker_fast_fails_after_outage():
    calls = {"count": 0}

    class FailingTavilyClient:
        async def search(self, **_kwargs):
            calls["count"] += 1
            raise RuntimeError("tavily down")

    service = SearchService(api_key="dummy-key", timeout_seconds=1.0, max_retries=1, circuit_cooldown_seconds=60.0)
    service._client = FailingTavilyClient()  # type: ignore[assignment]

    with pytest.raises(ExternalServiceError):
        await service.search("cricket updates")
    assert calls["count"] == 2

    with pytest.raises(ExternalServiceError, match="circuit open"):
        await service.search("cricket updates")
    assert calls["count"] == 2
