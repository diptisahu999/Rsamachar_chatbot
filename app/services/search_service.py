"""Reusable async web search service backed by the Tavily Search API.

Features:
- Async calls via `AsyncTavilyClient`
- Normalized result schema preserving title, URL, snippet, score, and publish date
- Configurable depth ("basic", "advanced", "fast", "ultra-fast") and topic ("general", "news", "finance")
- Bounded retries with exponential backoff and explicit timeout handling
- Safe no-op degradation when `TAVILY_API_KEY` is not configured
"""

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Literal

from tavily import AsyncTavilyClient

from app.core.config import get_settings
from app.core.exceptions import ExternalServiceError

SearchTopic = Literal["general", "news", "finance"]
SearchDepth = Literal["basic", "advanced", "fast", "ultra-fast"]


@dataclass(frozen=True)
class WebSearchResult:
    """Normalized web search hit ready for evidence grading and citation."""

    title: str
    url: str
    content: str
    score: float
    published_date: str | None = None


class SearchService:
    """Manages Tavily web search requests, retries, and response normalization."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: float = 5.0,
        max_retries: int = 1,
        circuit_cooldown_seconds: float = 60.0,
    ) -> None:
        settings = get_settings()
        self._api_key = (api_key if api_key is not None else settings.tavily_api_key).strip()
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._circuit_cooldown_seconds = circuit_cooldown_seconds
        self._circuit_open_until: float = 0.0
        self._client: AsyncTavilyClient | None = (
            AsyncTavilyClient(api_key=self._api_key) if self._api_key else None
        )

    @property
    def is_enabled(self) -> bool:
        """Return True when a Tavily API key is configured."""
        return self._client is not None

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        topic: SearchTopic = "news",
        search_depth: SearchDepth = "basic",
        time_range: str | None = None,
    ) -> list[WebSearchResult]:
        """Execute a Tavily search and return normalized results with preserved URLs.

        Args:
            query: Standalone search query (already rewritten by `query_analyzer`).
            max_results: Maximum number of results to return (clamped to 1..10).
            topic: Tavily search vertical ("general", "news", or "finance").
            search_depth: Retrieval depth ("basic", "advanced", "fast", "ultra-fast").
            time_range: Optional recency filter ("day", "week", "month", "year").
        """
        if not self._client:
            raise ExternalServiceError(
                "Web search is disabled because TAVILY_API_KEY is not configured."
            )

        if self._circuit_cooldown_seconds > 0 and time.monotonic() < self._circuit_open_until:
            raise ExternalServiceError(
                "Tavily web search temporarily bypassed (circuit open after recent failure)."
            )

        clamped_max = max(1, min(max_results, 10))
        kwargs: dict[str, Any] = {
            "query": query,
            "max_results": clamped_max,
            "topic": topic,
            "search_depth": search_depth,
            "include_answer": False,
        }
        if time_range:
            kwargs["time_range"] = time_range

        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                raw_response = await asyncio.wait_for(
                    self._client.search(**kwargs),
                    timeout=self._timeout_seconds,
                )
                self._circuit_open_until = 0.0
                return self._normalize_results(raw_response)
            except (asyncio.TimeoutError, Exception) as exc:
                last_error = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(0.25 * (2**attempt))  # Exponential backoff

        if self._circuit_cooldown_seconds > 0:
            self._circuit_open_until = time.monotonic() + self._circuit_cooldown_seconds
        raise ExternalServiceError(
            f"Tavily web search failed after {self._max_retries + 1} attempts: {last_error}"
        )

    @staticmethod
    def _normalize_results(raw_response: dict[str, Any]) -> list[WebSearchResult]:
        """Extract clean snippet/title/URL entries from Tavily's JSON payload."""
        items = raw_response.get("results") or []
        normalized: list[WebSearchResult] = []
        for item in items:
            url = str(item.get("url") or "").strip()
            content = str(item.get("content") or "").strip()
            if not url or not content:
                continue
            normalized.append(
                WebSearchResult(
                    title=str(item.get("title") or url).strip(),
                    url=url,
                    content=content,
                    score=float(item.get("score") or 0.0),
                    published_date=item.get("published_date"),
                )
            )
        return normalized
