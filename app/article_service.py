"""Article fetching, HTML cleaning, and TTL caching for Rsamachar API."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

from app.config import Settings, get_settings
from app.models import Article, CategoryInfo

logger = logging.getLogger(__name__)

_URL_ONLY_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_INLINE_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_RELATED_PREFIX_RE = re.compile(r"^(यह\s+भी\s+पढ़ें|ये\s+भी\s+पढ़ें)\s*[-:：]?", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")


def _parse_bool_flag(value: Any) -> bool:
    """Normalize string/int/bool flags like '0'/'1'/True/False."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return False


def clean_html_description(raw_html: str | None) -> tuple[list[str], str]:
    """Extract clean paragraphs and joined text from Rsamachar HTML description."""
    if not raw_html:
        return [], ""

    soup = BeautifulSoup(raw_html, "html.parser")
    paragraphs: list[str] = []

    blocks = soup.find_all(["p", "li", "h1", "h2", "h3", "h4"])
    if not blocks:
        blocks = [soup]

    for block in blocks:
        # Remove anchors inside "यह भी पढ़ें-" promo blocks cleanly.
        raw_text = html.unescape(block.get_text(" ", strip=True)).replace("\xa0", " ")
        text = _MULTI_SPACE_RE.sub(" ", raw_text).strip()
        if not text:
            continue
        if _RELATED_PREFIX_RE.match(text):
            continue

        # Strip standalone or trailing raw social/video embed URLs.
        text = _INLINE_URL_RE.sub("", text)
        text = _MULTI_SPACE_RE.sub(" ", text).strip(" -|,\u200b")
        if not text or _URL_ONLY_RE.match(text):
            continue
        if len(text) < 3:
            continue

        if not paragraphs or paragraphs[-1] != text:
            paragraphs.append(text)

    clean_text = "\n".join(paragraphs)
    return paragraphs, clean_text


def normalize_article(raw: dict[str, Any]) -> Article:
    """Convert a raw API article object into a clean Article model."""
    paragraphs, clean_text = clean_html_description(raw.get("description"))
    brief = raw.get("brief_description")
    if isinstance(brief, str):
        brief = _MULTI_SPACE_RE.sub(" ", html.unescape(brief).replace("\xa0", " ")).strip() or None

    summary = brief or (paragraphs[0] if paragraphs else raw.get("title", ""))
    if len(summary) > 260:
        summary = summary[:257].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."

    cat_raw = raw.get("category") or {}
    category = CategoryInfo(
        name=str(cat_raw.get("name") or "समाचार"),
        slug=str(cat_raw.get("slug") or "news"),
    )

    return Article(
        id=int(raw["id"]),
        title=str(raw.get("title") or "").strip(),
        color_title=raw.get("color_title"),
        sub_title=raw.get("sub_title"),
        is_breaking=_parse_bool_flag(raw.get("is_breaking")),
        brief_description=brief,
        clean_text=clean_text,
        paragraphs=paragraphs,
        summary=summary,
        full_url=str(raw.get("full_url") or "").strip(),
        index=int(raw.get("index") or 0),
        thumbnail_url=raw.get("thumbnail_url"),
        image_url=raw.get("image_url"),
        is_live_blog=bool(raw.get("is_live_blog")),
        live_status=raw.get("live_status"),
        category=category,
    )


class ArticleService:
    """Manages fetching, caching, and fallback loading of Rsamachar articles."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._articles: list[Article] = []
        self._last_fetched_at: float = 0.0
        self._feed_source: str = "uninitialized"
        self._lock = asyncio.Lock()

    @property
    def feed_source(self) -> str:
        return self._feed_source

    @property
    def cache_age_seconds(self) -> float | None:
        if self._last_fetched_at <= 0:
            return None
        return round(time.monotonic() - self._last_fetched_at, 1)

    def _is_cache_valid(self) -> bool:
        if not self._articles or self._last_fetched_at <= 0:
            return False
        return (time.monotonic() - self._last_fetched_at) < self.settings.article_cache_ttl_seconds

    async def get_articles(self, force_refresh: bool = False) -> list[Article]:
        """Return cached articles or refresh from the Rsamachar API."""
        if not force_refresh and self._is_cache_valid():
            return self._articles

        async with self._lock:
            if not force_refresh and self._is_cache_valid():
                return self._articles

            fetched = await self._fetch_from_remote()
            if fetched is not None:
                self._articles = fetched
                self._last_fetched_at = time.monotonic()
                self._feed_source = "live_api"
                return self._articles

            if self._articles:
                logger.warning("Remote API unavailable; serving stale cached articles.")
                self._feed_source = "stale_cache"
                return self._articles

            sample = self._load_sample_articles(self.settings.sample_articles_path)
            self._articles = sample
            self._last_fetched_at = time.monotonic()
            self._feed_source = "sample_fallback"
            return self._articles

    def _build_request_headers(self) -> dict[str, str]:
        """Build HTTP headers for the Rsamachar API request."""
        headers = {"Accept": "application/json", "User-Agent": "RsamacharChatbot/1.0"}
        token = self.settings.rsamachar_api_token.strip()
        if token:
            headers["Authorization"] = token if token.lower().startswith("bearer ") else f"Bearer {token}"
        custom_name = self.settings.rsamachar_api_header_name.strip()
        custom_val = self.settings.rsamachar_api_header_value.strip()
        if custom_name and custom_val:
            headers[custom_name] = custom_val
        return headers

    def _build_query_params(
        self,
        limit: int | None = None,
        offset: int | None = None,
        search: str | None = None,
    ) -> dict[str, str | int]:
        """Build query parameters (limit, offset, search) for Rsamachar API."""
        params: dict[str, str | int] = {
            "limit": limit if limit is not None else self.settings.rsamachar_api_limit,
            "offset": offset if offset is not None else self.settings.rsamachar_api_offset,
        }
        if search and search.strip():
            params["search"] = search.strip()
        return params

    async def search_remote(
        self,
        search: str,
        limit: int = 10,
        offset: int = 0,
    ) -> list[Article]:
        """Query the live Rsamachar API directly with ?limit=&offset=&search=."""
        if not search.strip():
            return []
        fetched = await self._fetch_from_remote(limit=limit, offset=offset, search=search.strip())
        return fetched or []

    async def _fetch_from_remote(
        self,
        limit: int | None = None,
        offset: int | None = None,
        search: str | None = None,
    ) -> list[Article] | None:
        """Fetch and validate articles from RSAMACHAR_API_URL."""
        params = self._build_query_params(limit=limit, offset=offset, search=search)
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.request_timeout_seconds,
                follow_redirects=True,
                headers=self._build_request_headers(),
            ) as client:
                response = await client.get(self.settings.rsamachar_api_url, params=params)
                response.raise_for_status()
                payload = response.json()
        except Exception as exc:
            logger.warning("Failed to fetch Rsamachar API (%s): %s", self.settings.rsamachar_api_url, exc)
            return None

        if not isinstance(payload, dict) or not payload.get("FLAG") or not isinstance(payload.get("DATA"), list):
            logger.warning("Unexpected Rsamachar API response structure.")
            return None

        articles: list[Article] = []
        for item in payload["DATA"]:
            if not isinstance(item, dict) or "id" not in item:
                continue
            try:
                articles.append(normalize_article(item))
            except Exception as exc:
                logger.warning("Skipping malformed article %s: %s", item.get("id"), exc)

        return articles or None

    @staticmethod
    def _load_sample_articles(path: Path) -> list[Article]:
        """Load fallback sample JSON from disk."""
        if not path.exists():
            logger.error("Sample articles file not found at %s", path)
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_list = payload.get("DATA", []) if isinstance(payload, dict) else []
        return [normalize_article(item) for item in raw_list if isinstance(item, dict) and "id" in item]
