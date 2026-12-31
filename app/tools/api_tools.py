"""LangChain @tool wrappers for RSamachar / external application APIs.

Tools validate inputs with Pydantic schemas and delegate execution to
`ExternalApiClient` so credentials and URLs stay outside LLM control.
"""

import html
import re
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.agent.media import deduplicate_videos, extract_videos_from_article, format_relative_time
from app.services.api_client import RSAMACHAR_SEARCH_API_NAME, ExternalApiClient

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INLINE_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_RELATED_PROMO_RE = re.compile(r"^(यह\s+भी\s+पढ़ें|ये\s+भी\s+पढ़ें)\s*[-:：]?", re.IGNORECASE)
_PUBLISHED_KEYS = ("published_at", "publish_date", "created_at", "updated_at", "date", "pub_date", "publishedAt")


def _extract_clean_text(raw: Any, max_chars: int) -> str:
    """Strip HTML, promo prefixes, and inline URLs, then truncate cleanly."""
    text = html.unescape(_HTML_TAG_RE.sub(" ", str(raw or ""))).replace("\xa0", " ")
    text = _RELATED_PROMO_RE.sub("", text.strip())
    text = _INLINE_URL_RE.sub("", text)
    text = " ".join(text.split()).strip(" -|,")
    if len(text) > max_chars:
        return text[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
    return text


def _extract_summary(item: dict[str, Any], max_chars: int = 280) -> str:
    """Prefer brief_description; fall back to clean plain-text snippet of HTML description."""
    return _extract_clean_text(item.get("brief_description") or item.get("description") or "", max_chars)


def _extract_content(item: dict[str, Any], max_chars: int = 650) -> str:
    """Extract clean plain-text body for grounded LLM synthesis (balanced for speed & facts)."""
    return _extract_clean_text(item.get("description") or item.get("brief_description") or "", max_chars)


def _extract_published_at(item: dict[str, Any]) -> str | None:
    for key in _PUBLISHED_KEYS:
        val = item.get(key)
        if val:
            return str(val).strip()
    return None


def _extract_category_info(item: dict[str, Any]) -> tuple[str | None, str | None]:
    cat = item.get("category")
    if isinstance(cat, dict):
        name = cat.get("name") or cat.get("title") or cat.get("slug")
        slug = cat.get("slug")
        return (str(name) if name else None, str(slug) if slug else None)
    return (str(cat) if cat else None, None)


def normalize_rsamachar_articles(payload: Any) -> list[dict[str, Any]]:
    """Normalize RSamachar /api/v1/py-articles-list articles into UI- & LLM-friendly cards."""
    raw_items: list[Any] = []
    if isinstance(payload, dict) and isinstance(payload.get("DATA"), list):
        raw_items = payload["DATA"]
    elif isinstance(payload, dict) and isinstance(payload.get("items"), list):
        raw_items = payload["items"]
    elif isinstance(payload, list):
        raw_items = payload

    articles: list[dict[str, Any]] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        cat_name, cat_slug = _extract_category_info(entry)
        published_at = _extract_published_at(entry)
        videos = extract_videos_from_article(entry, source="RSamachar", published_at=published_at)
        articles.append(
            {
                "id": entry.get("id"),
                "title": str(entry.get("title") or "").strip(),
                "sub_title": entry.get("sub_title"),
                "summary": _extract_summary(entry),
                "content": _extract_content(entry),
                "category": cat_name,
                "category_name": cat_name or "समाचार",
                "category_slug": cat_slug or "news",
                "is_breaking": str(entry.get("is_breaking", "")).lower() in {"1", "true", "yes"},
                "is_live_blog": bool(entry.get("is_live_blog", False)),
                "live_status": entry.get("live_status"),
                "thumbnail_url": entry.get("thumbnail_url"),
                "image_url": entry.get("image_url"),
                "full_url": str(entry.get("full_url") or "").strip(),
                "published_at": published_at,
                "published_label": format_relative_time(published_at),
                "source_type": "api",
                "videos": videos,
            }
        )
    return articles


class RSamacharSearchInput(BaseModel):
    """Validated query parameters for the RSamachar GET /api/v1/py-articles-list endpoint."""

    search: str | None = Field(
        default=None,
        max_length=200,
        description="Search keyword or topic (e.g. 'gujarat').",
    )
    limit: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Maximum number of records to return (default 4 for fast concise answers).",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Pagination offset starting from 0.",
    )


class BreakingNewsQueryInput(BaseModel):
    """Validated arguments for fetching RSamachar breaking/latest bulletins."""

    category: str = Field(default="national", min_length=1, max_length=64)
    limit: int = Field(default=5, ge=1, le=20)
    tenant_id: str = Field(..., min_length=1, max_length=128)


class ArticleLookupInput(BaseModel):
    """Validated arguments for looking up a single article by ID."""

    article_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=128)


def build_api_tools(client: ExternalApiClient) -> list[Any]:
    """Construct bound LangChain tools backed by the given `ExternalApiClient`."""

    @tool("fetch_rsamachar_bulletins", args_schema=BreakingNewsQueryInput)
    async def fetch_rsamachar_bulletins(category: str, limit: int, tenant_id: str) -> dict[str, Any]:
        """Fetch latest news bulletins from RSamachar's external CMS API."""
        return await client.call(
            "rsamachar_bulletins",
            tenant_id=tenant_id,
            query_params={"category": category, "limit": limit},
        )

    @tool("get_rsamachar_article", args_schema=ArticleLookupInput)
    async def get_rsamachar_article(article_id: str, tenant_id: str) -> dict[str, Any]:
        """Retrieve a specific RSamachar article record by ID."""
        return await client.call(
            "rsamachar_article_detail",
            tenant_id=tenant_id,
            path_params={"article_id": article_id},
        )

    return [fetch_rsamachar_bulletins, get_rsamachar_article]


def build_rsamachar_search_tool(client: ExternalApiClient, *, tenant_id: str) -> Any:
    """Build the RSamachar GET /api/v1/py-articles-list tool with `tenant_id` bound server-side."""

    @tool("search_rsamachar_news", args_schema=RSamacharSearchInput)
    async def search_rsamachar_news(
        search: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Search RSamachar articles via GET /api/v1/py-articles-list using keyword, limit, and offset."""
        query_params: dict[str, Any] = {"limit": limit, "offset": offset}
        if search:
            query_params["search"] = search
        result = await client.call(
            RSAMACHAR_SEARCH_API_NAME,
            tenant_id=tenant_id,
            query_params=query_params,
        )
        payload = result.get("data")
        articles = normalize_rsamachar_articles(payload)
        videos = deduplicate_videos([v for a in articles for v in a.get("videos", [])])
        meta = {}
        if isinstance(payload, dict):
            for key in ("STATUS", "FLAG", "MESSAGE"):
                if key in payload:
                    meta[key] = payload[key]
        return {
            "api": result.get("api", RSAMACHAR_SEARCH_API_NAME),
            "status_code": result.get("status_code"),
            "query": query_params,
            "meta": meta,
            "articles": articles,
            "videos": videos,
            "data": payload,
        }

    return search_rsamachar_news
