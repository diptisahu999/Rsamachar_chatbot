"""Web search fallback using Google News RSS, Bing News RSS, and optional Serper Google API."""

from __future__ import annotations

import html
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import httpx
from bs4 import BeautifulSoup

from app.config import Settings, get_settings
from app.models import Article, ArticleCard, CategoryInfo
from app.search_engine import LanguageCode

logger = logging.getLogger(__name__)

_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass
class WebSearchResult:
    """Single live web/news search result."""

    title: str
    url: str
    snippet: str
    source: str = "Google News"
    published_at: str = ""


def _clean_snippet(raw: str | None) -> str:
    if not raw:
        return ""
    text = BeautifulSoup(html.unescape(raw), "html.parser").get_text(" ", strip=True)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def parse_rss_items(xml_text: str, default_source: str = "Google News", max_results: int = 4) -> list[WebSearchResult]:
    """Parse RSS 2.0 XML feed items into WebSearchResult objects."""
    if not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("Failed to parse RSS XML: %s", exc)
        return []

    results: list[WebSearchResult] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = _clean_snippet(item.findtext("description"))
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None and source_el.text else default_source

        if not title or not link:
            continue
        snippet = desc or title
        if len(snippet) > 260:
            snippet = snippet[:257].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."

        results.append(
            WebSearchResult(
                title=title,
                url=link,
                snippet=snippet,
                source=source,
                published_at=pub_date,
            )
        )
        if len(results) >= max_results:
            break

    return results


class WebSearchService:
    """Searches live web/news sources when no Rsamachar article matches."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def search(
        self,
        query: str,
        language: LanguageCode = "en",
        max_results: int | None = None,
    ) -> list[WebSearchResult]:
        """Search Serper (if configured), otherwise Google News RSS -> Bing News RSS."""
        limit = max_results or self.settings.web_search_max_results
        cleaned = query.strip()
        if not cleaned:
            return []

        if self.settings.serper_api_key.strip():
            serper_results = await self._search_serper(cleaned, limit)
            if serper_results:
                return serper_results

        google_results = await self._search_google_news_rss(cleaned, language=language, max_results=limit)
        if google_results:
            return google_results

        return await self._search_bing_news_rss(cleaned, max_results=limit)

    async def _search_serper(self, query: str, max_results: int) -> list[WebSearchResult]:
        """Query Google Search via Serper.dev when SERPER_API_KEY is configured."""
        try:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                resp = await client.post(
                    "https://google.serper.dev/search",
                    headers={
                        "X-API-KEY": self.settings.serper_api_key.strip(),
                        "Content-Type": "application/json",
                    },
                    json={"q": query, "gl": "in", "num": max_results},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("Serper web search failed: %s", exc)
            return []

        results: list[WebSearchResult] = []
        answer_box = data.get("answerBox") or {}
        if isinstance(answer_box, dict) and (answer_box.get("answer") or answer_box.get("snippet")):
            results.append(
                WebSearchResult(
                    title=str(answer_box.get("title") or query),
                    url=str(answer_box.get("link") or "https://www.google.com/search?q=" + query),
                    snippet=str(answer_box.get("answer") or answer_box.get("snippet")),
                    source="Google Answer",
                )
            )

        for item in data.get("organic", []):
            if len(results) >= max_results:
                break
            title = str(item.get("title") or "").strip()
            link = str(item.get("link") or "").strip()
            snippet = str(item.get("snippet") or "").strip()
            if title and link:
                results.append(WebSearchResult(title=title, url=link, snippet=snippet or title, source="Google Search"))
        return results

    async def _search_google_news_rss(
        self,
        query: str,
        language: LanguageCode,
        max_results: int,
    ) -> list[WebSearchResult]:
        """Fetch live Google News RSS items for the query (India locale)."""
        hl = "hi" if language == "hi" else "en-IN"
        ceid = "IN:hi" if language == "hi" else "IN:en"
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.request_timeout_seconds,
                follow_redirects=True,
                headers={"User-Agent": "RsamacharChatbot/1.0"},
            ) as client:
                resp = await client.get(
                    "https://news.google.com/rss/search",
                    params={"q": query, "hl": hl, "gl": "IN", "ceid": ceid},
                )
                resp.raise_for_status()
                return parse_rss_items(resp.text, default_source="Google News", max_results=max_results)
        except Exception as exc:
            logger.warning("Google News RSS search failed: %s", exc)
            return []

    async def _search_bing_news_rss(self, query: str, max_results: int) -> list[WebSearchResult]:
        """Fallback live Bing News RSS search."""
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.request_timeout_seconds,
                follow_redirects=True,
                headers={"User-Agent": "RsamacharChatbot/1.0"},
            ) as client:
                resp = await client.get(
                    "https://www.bing.com/news/search",
                    params={"q": query, "format": "rss", "mkt": "en-IN"},
                )
                resp.raise_for_status()
                return parse_rss_items(resp.text, default_source="Web News", max_results=max_results)
        except Exception as exc:
            logger.warning("Bing News RSS search failed: %s", exc)
            return []

    @staticmethod
    def to_articles(results: list[WebSearchResult]) -> list[Article]:
        """Convert WebSearchResult items into Article objects for LLM context."""
        articles: list[Article] = []
        for idx, res in enumerate(results, start=1):
            body = f"{res.snippet} (Source: {res.source}" + (f", Published: {res.published_at}" if res.published_at else "") + ")"
            articles.append(
                Article(
                    id=-idx,
                    title=res.title,
                    clean_text=body,
                    paragraphs=[body],
                    summary=res.snippet,
                    full_url=res.url,
                    category=CategoryInfo(name=res.source, slug="web-search"),
                )
            )
        return articles

    @staticmethod
    def to_cards(results: list[WebSearchResult]) -> list[ArticleCard]:
        """Convert WebSearchResult items into ArticleCard objects for the chat UI."""
        return [
            ArticleCard(
                id=-idx,
                title=res.title,
                summary=res.snippet,
                category_name=res.source,
                category_slug="web-search",
                full_url=res.url,
                score=1.0,
            )
            for idx, res in enumerate(results, start=1)
        ]

    @staticmethod
    def format_fallback_reply(query: str, results: list[WebSearchResult], language: LanguageCode) -> str:
        """Format live web search results when no LLM provider is active."""
        header = {
            "hi": f"Rsamachar फ़ीड में खबर नहीं मिली, लेकिन वेब/Google News से '{query}' के ताज़ा परिणाम मिले:",
            "hinglish": f"Rsamachar feed mein khabar nahi mili, lekin Web/Google News par '{query}' ke taaza results mile:",
            "en": f"No matching Rsamachar article was found, so here are live Google News / Web results for '{query}':",
        }[language]
        lines = [header]
        for idx, res in enumerate(results, start=1):
            pub = f" ({res.published_at})" if res.published_at else ""
            lines.append(f"{idx}. **{res.title}** — {res.source}{pub}\n   {res.snippet}")
        return "\n\n".join(lines)
