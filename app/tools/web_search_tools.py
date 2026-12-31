"""LangChain @tool wrapper exposing `SearchService` for public web lookups."""

from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.services.search_service import SearchService


class WebSearchInput(BaseModel):
    """Validated input schema for the Tavily web search tool."""

    query: str = Field(..., min_length=2, max_length=300, description="Public search query")
    max_results: int = Field(default=5, ge=1, le=10)
    topic: Literal["general", "news", "finance"] = Field(default="news")


def build_web_search_tool(service: SearchService) -> Any:
    """Construct a bound LangChain tool backed by the given `SearchService`."""

    @tool("web_search_public", args_schema=WebSearchInput)
    async def web_search_public(
        query: str,
        max_results: int = 5,
        topic: Literal["general", "news", "finance"] = "news",
    ) -> dict[str, Any]:
        """Search the public web via Tavily for current news and external facts."""
        results = await service.search(query, max_results=max_results, topic=topic)
        return {
            "source": "web_search",
            "results": [
                {
                    "title": r.title,
                    "url": r.url,
                    "content": r.content,
                    "score": r.score,
                    "published_date": r.published_date,
                }
                for r in results
            ],
        }

    return web_search_public
