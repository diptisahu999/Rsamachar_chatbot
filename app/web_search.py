"""Web search fallback using Google News RSS, Bing News RSS, and optional Serper Google API."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup

from app.config import Settings, get_settings
from app.models import Article, ArticleCard, CategoryInfo
from app.search_engine import LanguageCode

logger = logging.getLogger(__name__)

_MULTI_SPACE_RE = re.compile(r"\s+")
_PRICE_TYPO_RE = re.compile(r"\b(gold|silver|petrol|diesel|cng|lpg|share|stock|market)\s+prize\b", re.IGNORECASE)
_RATE_SIGNAL_RE = re.compile(r"(₹|rs\.?\s*\d|inr|\d[\d,]*\s*(?:per\s*10|gram|24k|22k|18k|%))", re.IGNORECASE)
_BOT_GATE_MARKERS = ("captcha", "cf-turnstile", "hcaptcha", "recaptcha", "verify you are human")


@dataclass
class WebSearchResult:
    """Single live web/news search result."""

    title: str
    url: str
    snippet: str
    source: str = "Google News"
    published_at: str = ""
    page_excerpt: str = ""


def _unwrap_bing_url(url: str) -> str:
    """Extract the real publisher URL if Bing RSS wrapped it in apiclick.aspx."""
    try:
        parsed = urlparse(url)
        if "bing.com" in parsed.netloc and "apiclick" in parsed.path:
            target = parse_qs(parsed.query).get("url", [None])[0]
            if target:
                return target
    except Exception:
        pass
    return url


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
        link = _unwrap_bing_url((item.findtext("link") or "").strip())
        desc = _clean_snippet(item.findtext("description"))
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None and source_el.text else default_source

        if not title or not link:
            continue
        snippet = desc or ""
        # Remove duplicated title prefix that RSS aggregators often repeat in description.
        if snippet.lower().startswith(title.lower()):
            snippet = snippet[len(title) :].strip(" -:|,")
        if not snippet:
            snippet = title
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

    @staticmethod
    def _normalize_web_query(query: str) -> str:
        """Fix common typos and expand Hinglish category terms for better web search results."""
        cleaned = _PRICE_TYPO_RE.sub(r"\1 price", query.strip())
        low = cleaned.lower()
        hinglish_web_map = {
            "khel": "India sports cricket news",
            "खेल": "खेल समाचार क्रिकेट",
            "siyasat": "India politics news",
            "manoranjan": "Bollywood entertainment news",
            "rashtriya": "India national news",
            "antarrashtriya": "world international news",
        }
        return hinglish_web_map.get(low, cleaned)

    async def search(
        self,
        query: str,
        language: LanguageCode = "en",
        max_results: int | None = None,
    ) -> list[WebSearchResult]:
        """Search Serper (if configured), otherwise Bing News RSS -> Google News RSS."""
        limit = max_results or self.settings.web_search_max_results
        cleaned = self._normalize_web_query(query)
        if not cleaned:
            return []

        results: list[WebSearchResult] = []
        if self.settings.serper_api_key.strip():
            results = await self._search_serper(cleaned, limit)

        if not results:
            # Prefer Bing News RSS first because its descriptions include actual article excerpts
            # and direct publisher URLs; fall back to Google News RSS if empty.
            results = await self._search_bing_news_rss(cleaned, max_results=limit)

        if not results:
            results = await self._search_google_news_rss(cleaned, language=language, max_results=limit)

        if results and not any(_RATE_SIGNAL_RE.search(r.snippet) for r in results):
            await self._enrich_with_page_excerpts(results[:2], cleaned)

        return results

    async def _enrich_with_page_excerpts(self, results: list[WebSearchResult], query: str) -> None:
        """Fetch top direct publisher pages briefly to extract actual figures/prices if RSS lacked them."""
        query_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9\u0900-\u097F]+", query) if len(w) >= 3}

        async def fetch_one(res: WebSearchResult) -> None:
            if "news.google.com" in res.url:
                return
            try:
                async with httpx.AsyncClient(
                    timeout=3.0,
                    follow_redirects=True,
                    headers={"User-Agent": "Mozilla/5.0 (compatible; RsamacharChatbot/1.0)"},
                ) as client:
                    resp = await client.get(res.url)
                    if resp.status_code >= 400 or "html" not in resp.headers.get("content-type", ""):
                        return
                    raw_html = resp.text[:250_000]
            except Exception:
                return

            low_html = raw_html.lower()
            if any(marker in low_html for marker in _BOT_GATE_MARKERS):
                return

            soup = BeautifulSoup(raw_html, "html.parser")
            for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
                tag.decompose()

            chosen: list[str] = []
            for p in soup.find_all(["p", "li", "td"]):
                txt = _MULTI_SPACE_RE.sub(" ", html.unescape(p.get_text(" ", strip=True))).strip()
                if len(txt) < 25 or len(txt) > 450:
                    continue
                low_txt = txt.lower()
                if _RATE_SIGNAL_RE.search(txt) or sum(1 for w in query_words if w in low_txt) >= 2:
                    if txt not in chosen:
                        chosen.append(txt)
                    if len(" ".join(chosen)) >= 900:
                        break

            if chosen:
                res.page_excerpt = "\n".join(chosen)

        await asyncio.gather(*(fetch_one(r) for r in results), return_exceptions=True)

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
            extra = f"\n{res.page_excerpt}" if res.page_excerpt else ""
            body = (
                f"{res.snippet}{extra}\n(Source: {res.source}"
                + (f", Published: {res.published_at}" if res.published_at else "")
                + ")"
            )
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
        """Format live web search results cleanly without internal fallback phrasing."""
        header = {
            "hi": f"'{query}' से जुड़ी ताज़ा जानकारी:",
            "hinglish": f"'{query}' se judi taaza jaankari:",
            "en": f"Here are the latest updates for '{query}':",
        }[language]
        lines = [header]
        for idx, res in enumerate(results, start=1):
            pub = f" ({res.published_at})" if res.published_at else ""
            snippet_line = f"\n   {res.snippet}" if res.snippet and res.snippet.lower() != res.title.lower() else ""
            lines.append(f"{idx}. **{res.title}** — {res.source}{pub}{snippet_line}")
        return "\n\n".join(lines)
