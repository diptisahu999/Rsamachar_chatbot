"""LangGraph node implementations for Phase 6.

Retrieval nodes expose clean extension hooks so Phases 7 & 8 can plug in
Tavily search, evidence evaluation, and grounded streaming generation.
"""

import asyncio
from datetime import datetime, timedelta, timezone
import re
from typing import Any
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field

from app.agent.filters import extract_date_and_location
from app.agent.language import build_suggestions, detect_language, language_instruction
from app.agent.llm import stream_anthropic_raw
from app.agent.media import deduplicate_videos, extract_videos_from_web_results, format_relative_time
from app.agent.memory import build_conversation_context, to_langchain_messages
from app.agent.prompts import RESPONSE_GENERATOR_SYSTEM_PROMPT, build_generator_system_prompt, get_today_ist_label
from app.agent.spellfix import normalize_query_typos
from app.agent.state import AgentState, QueryAnalysis
from app.core.config import get_settings
from app.services.api_client import RSAMACHAR_SEARCH_API_NAME, ExternalApiClient
from app.tools.api_tools import build_rsamachar_search_tool

_LANG_LABELS = {"hi": "Hindi", "en": "English", "hinglish": "Hinglish"}


def _emit_stage(stage: str, message: str) -> None:
    """Emit a live dynamic status update inside LangGraph custom streaming; no-op in unit tests."""
    try:
        writer = get_stream_writer()
        writer({"stage": stage, "message": message})
    except Exception:
        return


def _emit_token(text: str) -> bool:
    """Emit a streamed LLM text delta via LangGraph custom stream. Returns True if emitted."""
    try:
        writer = get_stream_writer()
        writer({"token": text})
        return True
    except Exception:
        return False

_SEARCH_STOPWORDS = {
    # English
    "a", "an", "and", "are", "about", "articles", "article", "breaking",
    "bulletins", "bulletin", "fetch", "find", "for", "from", "get", "give",
    "headlines", "in", "is", "latest", "list", "live", "me", "news", "of",
    "on", "please", "recent", "rsamachar", "search", "show", "stories", "story",
    "summarize", "summary", "tell", "the", "today", "todays", "top", "update",
    "updates", "what", "yesterday",
    # Hinglish
    "aaj", "aur", "batao", "bataye", "chahiye", "dikhao", "hai", "hain", "ka",
    "kal", "ke", "ki", "khabar", "khabre", "khabren", "kya", "mein", "muje",
    "mujhe", "parso", "parson", "samachar", "taza", "taaza",
    # Hindi
    "आज", "कल", "की", "के", "का", "क्या", "खबर", "खबरें", "ख़बर", "ख़बरें", "चाहिए",
    "ताजा", "ताज़ा", "दिखाओ", "न्यूज़", "न्यूज", "परसों", "बताओ", "बताएं", "ब्रेकिंग",
    "मुझे", "लाइव", "समाचार", "है", "हैं", "अपडेट",
}

_FOLLOWUP_REFERENCE_RE = re.compile(
    r"\b(it|that|this|those|these|them|more|second|first|third|previous|above|same|translate|english|hindi|hinglish)\b|"
    r"(#\d+)|"
    r"(उस|इस|यह|ये|ऊपर|पहली|दूसरी|तीसरी|अनुवाद|विस्तार)",
    re.IGNORECASE,
)

_CONVERSATION_ONLY_RE = re.compile(
    r"\b(translate|rephrase|rewrite|repeat|shorter|simplify|"
    r"(?:in|into|to)\s+(?:hindi|english|hinglish)|"
    r"first\s+(?:topic|question|query|message)|"
    r"what\s+(?:did|was)\s+i\s+ask|"
    r"earlier\s+(?:topic|question|message|response|answer)|"
    r"previous\s+(?:response|answer|message|reply)|"
    r"last\s+(?:response|answer|message|reply)|"
    r"summarize\s+(?:that|this|above|it|the\s+above))\b|"
    r"(अनुवाद|हिंदी\s*में\s*बता|ऊपर\s*वाला|पिछला\s*जवाब)",
    re.IGNORECASE,
)


def _extract_search_keyword(query: str) -> str | None:
    """Derive a compact search phrase from a natural-language query."""
    tokens = re.findall(r"[\w\u0900-\u097F\u0A80-\u0AFF]+", query.lower())
    keywords = [t for t in tokens if t not in _SEARCH_STOPWORDS and len(t) > 1]
    return " ".join(keywords[:3]) if keywords else None


def _extract_search_candidates(query: str) -> list[str]:
    """Build ordered search candidates (most specific → broadest) for parallel fast lookup."""
    tokens = re.findall(r"[\w\u0900-\u097F\u0A80-\u0AFF]+", query.lower())
    keywords = [t for t in tokens if t not in _SEARCH_STOPWORDS and len(t) > 1]
    if not keywords:
        return []
    candidates: list[str] = []
    if len(keywords) >= 3:
        candidates.append(" ".join(keywords[:3]))
    if len(keywords) >= 2:
        candidates.append(" ".join(keywords[:2]))
    candidates.append(keywords[0])
    return list(dict.fromkeys(candidates))


def _is_contextual_followup(query: str, has_history: bool) -> bool:
    """Return True when the query likely depends on earlier turns instead of a standalone API fetch."""
    return has_history and bool(_FOLLOWUP_REFERENCE_RE.search(query or ""))


def _is_conversation_only_followup(query: str, has_history: bool) -> bool:
    """Return True for follow-ups answerable purely from chat history (translate, recap, meta)."""
    return has_history and bool(_CONVERSATION_ONLY_RE.search(query or ""))


_FOLLOWUPS_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:\*{1,2}|#{1,3}\s*)?FOLLOWUPS?\s*(?:\*{1,2})?\s*:\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_CITE_TAG_RE = re.compile(r"<\s*Cite\b[^>]*?/?>|<\s*/\s*Cite\s*>", re.IGNORECASE | re.DOTALL)
_Q_PREFIX_RE = re.compile(r"^(?:Q\s*[1-4]\s*\??\s*)", re.IGNORECASE)


_UI_TAG_RE = re.compile(r"</?(?:badge|text|pill|tag|span|chip|label)\b[^>]*>", re.IGNORECASE)
_PUBLISHED_BRACKET_RE = re.compile(r"\[Published:\s*([^\]]+)\]", re.IGNORECASE)


def _strip_internal_tags(text: str) -> str:
    """Remove leaked router XML/UI tags and bracketed `[Published: ...]` metadata markers."""
    cleaned = _CITE_TAG_RE.sub("", text or "")
    cleaned = _UI_TAG_RE.sub("", cleaned)
    cleaned = _PUBLISHED_BRACKET_RE.sub(lambda m: f"({m.group(1).strip()})", cleaned)
    cleaned = re.sub(r"\*{3,}", "**", cleaned)
    return cleaned


def _dedupe_repeated_text(text: str) -> str:
    """Collapse repeated paragraphs or duplicate lines emitted by flaky proxy streams."""
    raw = (text or "").strip()
    if not raw:
        return ""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()]
    seen_norm: set[str] = set()
    kept: list[str] = []
    for para in paragraphs:
        norm = re.sub(r"[\s*`]+", " ", para).strip().lower()
        if not norm:
            continue
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        # Drop exact duplicated sentence substrings pasted back-to-back inside one paragraph
        if len(para) >= 40:
            half_matches = re.search(r"(.{24,}?)\s*\1+", para)
            if half_matches:
                para = re.sub(r"(.{24,}?)\s*\1+", r"\1", para)
        kept.append(para)
    return "\n\n".join(kept).strip()


def _sanitize_followup_item(raw_item: str) -> str:
    """Clean one follow-up chip: drop `Q1?` labels, leaked prose after `?`, and stray tags."""
    item = _strip_internal_tags(raw_item).strip()
    item = item.lstrip("-*•0123456789.) ").strip().strip("*").strip()
    item = _Q_PREFIX_RE.sub("", item).strip()
    # If the proxy glued the body answer after the question mark, keep only the question
    if "?" in item:
        q_part, rest = item.split("?", 1)
        if q_part.strip() and len(rest.strip()) > 3:
            item = q_part.strip() + "?"
    return item.strip()


def _split_answer_and_followups(raw_text: str) -> tuple[str, list[str]]:
    """Strip internal tags, deduplicate repeated blocks, and extract `FOLLOWUPS:` chips."""
    text = _strip_internal_tags(raw_text or "").strip()
    match = _FOLLOWUPS_LINE_RE.search(text)
    if not match:
        return _dedupe_repeated_text(text), []
    cleaned_answer = _dedupe_repeated_text(text[: match.start()].strip())
    raw_items = match.group(1).strip().splitlines()[0]
    followups: list[str] = []
    seen: set[str] = set()
    for part in raw_items.split("|"):
        clean = _sanitize_followup_item(part)
        if clean and len(clean) <= 120 and clean.lower() not in seen:
            seen.add(clean.lower())
            followups.append(clean)
    return cleaned_answer, followups[:4]


def _extract_message_text(content: Any) -> str:
    """Normalize plain strings and Anthropic content-block lists into text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content) if content is not None else ""


def _iter_api_articles(api_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect normalized article records across one or more API tool-call outputs."""
    articles: list[dict[str, Any]] = []
    for item in api_data.get("items") or []:
        if isinstance(item, dict) and isinstance(item.get("articles"), list):
            articles.extend(a for a in item["articles"] if isinstance(a, dict))
    return articles


def _latest_user_query(state: AgentState) -> str:
    """Extract query from state or fall back to the most recent HumanMessage."""
    if state.get("query"):
        return state["query"]
    for msg in reversed(state.get("messages") or []):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content", ""))
    return ""


_HINGLISH_WEB_FILLER = {
    "aj", "aaj", "koi", "kya", "h", "hai", "hain", "batao", "bataye", "dikhao",
    "ki", "ka", "ke", "mein", "par", "kuch", "chal", "raha", "rahi", "rahe",
    "hua", "hui", "abhi", "muje", "mujhe", "chahiye", "new", "khabar",
    "tarikh", "tareekh", "taarikh", "latest", "today", "todays", "taza", "taaza",
}
_RECENCY_TRIGGER_RE = re.compile(
    r"\b(today|todays|today's|aaj|aj|latest|live|score|scores|match|schedule|breaking|update|updates|abhi|now)\b|"
    r"(आज|ताज़ा|ताजा|लाइव|ब्रेकिंग|अपडेट|मैच|स्कोर)",
    re.IGNORECASE,
)
_LOW_QUALITY_WEB_DOMAINS = (
    "youtube.com", "youtu.be", "instagram.com", "facebook.com", "twitter.com", "x.com", "reddit.com",
)


def _clean_web_snippet(text: str, max_chars: int = 260) -> str:
    """Strip markdown headings and object-replacement noise from Tavily snippets."""
    cleaned = str(text or "").replace("\ufffc", " ")
    cleaned = re.sub(r"#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def _build_web_search_query(raw_query: str) -> tuple[str, str | None]:
    """Normalize Hinglish/English web queries and choose a Tavily `time_range`."""
    text = (raw_query or "").strip()
    q_filters = extract_date_and_location(text)
    needs_recency = bool(_RECENCY_TRIGGER_RE.search(text))
    tokens = re.findall(r"[\w\u0900-\u097F\u0A80-\u0AFF]+", text.lower())
    core = [t for t in tokens if t not in _HINGLISH_WEB_FILLER and len(t) > 1]
    base_query = " ".join(core) if core else text
    if q_filters.date_from and not needs_recency:
        # Preserve explicit historical dates like "20 December 2026" without forcing recency
        from datetime import datetime
        try:
            date_label = datetime.strptime(q_filters.date_from, "%Y-%m-%d").strftime("%d %B %Y")
            if date_label.lower() not in base_query.lower():
                base_query = f"{base_query} {date_label}"
        except ValueError:
            pass
        return base_query, "month"
    if needs_recency:
        # Rely on Tavily `time_range="week"` for recency instead of literal today's date string
        # (putting "30 December 2026" in the query pulls unrelated global Dec 30 articles!)
        if "cricket" in base_query and "score" not in base_query and "schedule" not in base_query:
            base_query = f"{base_query} schedule live score"
        elif "news" not in base_query and "score" not in base_query and "match" not in base_query:
            base_query = f"{base_query} news"
        return base_query, "week"
    return base_query, None


_IST = timezone(timedelta(hours=5, minutes=30))


def _article_ist_date(raw_value: Any) -> str | None:
    """Convert an article's `published_at` value into an IST `YYYY-MM-DD` date string."""
    if raw_value is None or raw_value == "":
        return None
    if isinstance(raw_value, (int, float)):
        return datetime.fromtimestamp(float(raw_value), tz=_IST).strftime("%Y-%m-%d")
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        return datetime.fromtimestamp(float(text), tz=_IST).strftime("%Y-%m-%d")
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_IST)
    return dt.astimezone(_IST).strftime("%Y-%m-%d")


def _filter_api_articles_by_date(
    articles: list[dict[str, Any]],
    *,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    """Drop API articles whose IST date falls outside the explicitly requested past/date window."""
    if not date_from and not date_to:
        return articles
    filtered: list[dict[str, Any]] = []
    for art in articles:
        art_date = _article_ist_date(art.get("published_at"))
        if art_date is None:
            continue
        if date_from and art_date < date_from:
            continue
        if date_to and art_date > date_to:
            continue
        filtered.append(art)
    return filtered


def _build_article_cards(
    source_results: dict[str, Any],
    max_cards: int = 8,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    """Build normalized ArticleCard dicts from API and web search payloads."""
    cards: list[dict[str, Any]] = []
    api_data = source_results.get("api") or {}
    if isinstance(api_data, dict):
        api_articles = _filter_api_articles_by_date(
            _iter_api_articles(api_data),
            date_from=date_from,
            date_to=date_to,
        )
        for art in api_articles:
            cards.append(
                {
                    "id": art.get("id"),
                    "title": art.get("title") or "RSamachar Article",
                    "summary": art.get("summary") or "",
                    "category_name": art.get("category_name") or art.get("category") or "समाचार",
                    "category_slug": art.get("category_slug") or "news",
                    "is_breaking": bool(art.get("is_breaking", False)),
                    "is_live_blog": bool(art.get("is_live_blog", False)),
                    "live_status": art.get("live_status"),
                    "thumbnail_url": art.get("thumbnail_url"),
                    "image_url": art.get("image_url"),
                    "full_url": art.get("full_url") or "",
                    "published_at": art.get("published_at"),
                    "published_label": art.get("published_label"),
                    "source_type": art.get("source_type") or "api",
                }
            )

    rag_data = source_results.get("rag") or {}
    if isinstance(rag_data, dict):
        seen_urls = {c.get("full_url") for c in cards if c.get("full_url")}
        for chunk in rag_data.get("chunks") or []:
            meta = chunk.get("metadata") or {}
            full_url = meta.get("full_url") or ""
            if full_url and full_url in seen_urls:
                continue
            if full_url:
                seen_urls.add(full_url)
            cards.append(
                {
                    "id": chunk.get("document_id"),
                    "title": chunk.get("title") or "RSamachar Archive",
                    "summary": (chunk.get("content") or "")[:260],
                    "category_name": meta.get("category_name") or "Archive",
                    "category_slug": meta.get("category_slug") or "archive",
                    "is_breaking": bool(meta.get("is_breaking", False)),
                    "is_live_blog": bool(meta.get("is_live_blog", False)),
                    "live_status": meta.get("live_status"),
                    "thumbnail_url": meta.get("thumbnail_url"),
                    "image_url": meta.get("image_url"),
                    "full_url": full_url,
                    "published_at": meta.get("published_at"),
                    "published_label": format_relative_time(meta.get("published_at")) or meta.get("published_label"),
                    "source_type": "rag",
                }
            )

    web_data = source_results.get("web_search") or {}
    if isinstance(web_data, dict):
        for idx, hit in enumerate(web_data.get("results") or [], start=1):
            pub_raw = hit.get("published_date")
            cards.append(
                {
                    "id": -idx,
                    "title": hit.get("title") or "News Report",
                    "summary": _clean_web_snippet(hit.get("content") or "", max_chars=260),
                    "category_name": "समाचार",
                    "category_slug": "news",
                    "is_breaking": False,
                    "is_live_blog": False,
                    "live_status": None,
                    "thumbnail_url": None,
                    "image_url": None,
                    # Do not expose external Tavily URLs on user-facing article cards
                    "full_url": "",
                    "published_at": pub_raw,
                    "published_label": format_relative_time(pub_raw),
                    "source_type": "web_search",
                }
            )
    return cards[:max_cards]


def _collect_videos(source_results: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect deduplicated related videos from API articles, RAG chunks, and web search results."""
    collected: list[dict[str, Any]] = []
    api_data = source_results.get("api") or {}
    if isinstance(api_data, dict):
        for item in api_data.get("items") or []:
            if isinstance(item, dict) and isinstance(item.get("videos"), list):
                collected.extend(v for v in item["videos"] if isinstance(v, dict))
        for art in _iter_api_articles(api_data):
            if isinstance(art.get("videos"), list):
                collected.extend(v for v in art["videos"] if isinstance(v, dict))

    rag_data = source_results.get("rag") or {}
    if isinstance(rag_data, dict):
        for chunk in rag_data.get("chunks") or []:
            meta = chunk.get("metadata") or {}
            if isinstance(meta.get("videos"), list):
                collected.extend(v for v in meta["videos"] if isinstance(v, dict))

    web_data = source_results.get("web_search") or {}
    if isinstance(web_data, dict) and isinstance(web_data.get("results"), list):
        collected.extend(extract_videos_from_web_results(web_data["results"]))

    return deduplicate_videos(collected)


_EXTERNAL_TECH_OR_GLOBAL_RE = re.compile(
    r"\b(?:google|gemini|gmail|openai|chatgpt|claude|anthropic|perplexity|deepseek|"
    r"microsoft|apple|nvidia|tesla|spacex|nasa|meta|bitcoin|crypto|ethereum|"
    r"artificial\s+intelligence|ai|llm|gpt|cybersecurity|software)\b",
    re.IGNORECASE,
)


async def query_analyzer_node(
    state: AgentState,
    classifier_llm: Any | None = None,
    *,
    api_only: bool = False,
) -> dict[str, Any]:
    """Classify intent, detect reply language, and choose retrieval sources."""
    raw_query = _latest_user_query(state)
    corrected_query = normalize_query_typos(raw_query)
    detected_lang = detect_language(corrected_query, override=state.get("language", "auto"))
    _emit_stage("analyzing", f"Understanding query ({_LANG_LABELS.get(detected_lang, detected_lang)})...")

    if api_only:
        if _is_conversation_only_followup(corrected_query, bool(state.get("history"))):
            _emit_stage("thinking", "Checking conversation context...")
            return {
                "query": raw_query,
                "rewritten_query": corrected_query,
                "detected_language": detected_lang,
                "category": "GENERAL",
                "selected_sources": [],
            }
        return {
            "query": raw_query,
            "rewritten_query": corrected_query,
            "detected_language": detected_lang,
            "category": "APPLICATION_DATA",
            "selected_sources": ["api"],
        }

    # Conversation-only follow-ups skip all retrieval in hybrid mode too
    if _is_conversation_only_followup(corrected_query, bool(state.get("history"))):
        _emit_stage("thinking", "Checking conversation context...")
        return {
            "query": raw_query,
            "rewritten_query": corrected_query,
            "detected_language": detected_lang,
            "category": "GENERAL",
            "selected_sources": [],
        }

    if classifier_llm is not None:
        structured = classifier_llm.with_structured_output(QueryAnalysis)
        analysis: QueryAnalysis = await structured.ainvoke(corrected_query)
        return {
            "query": raw_query,
            "rewritten_query": normalize_query_typos(analysis.rewritten_query or corrected_query),
            "detected_language": detected_lang,
            "category": analysis.category,
            "selected_sources": analysis.sources,
        }

    # Deterministic heuristic routing when running without an injected classifier LLM
    lowered = corrected_query.lower()
    q_filters = extract_date_and_location(corrected_query)
    is_explicit_rsamachar = any(w in lowered for w in ("rsamachar", "bulletin", "bulletins"))
    if (
        any(
            k in lowered
            for k in (
                "cricket", "sports", "ipl", "t20", "t20i", "odi", "test match", "bbl", "ispl",
                "match", "mtch", "score", "scores", "who won", "who win", "winner",
                "series", "trophy", "football", "fifa",
                "world", "stock", "sensex", "nifty", "gold", "silver", "weather", "external",
                "क्रिकेट", "खेल", "टी20", "मैच", "जीता", "जीती", "स्कोर", "मौसम", "सोना", "शेयर",
            )
        )
        or (_EXTERNAL_TECH_OR_GLOBAL_RE.search(lowered) and not is_explicit_rsamachar)
    ):
        category, sources = "EXTERNAL_KNOWLEDGE", ["web_search"]
    elif (q_filters.location or q_filters.date_from) and not any(k in lowered for k in ("today", "todays", "today's", "aaj", "aj", "आज")) and get_settings().rag_enabled:
        category, sources = "INTERNAL_KNOWLEDGE", ["rag"]
    elif any(
        k in lowered
        for k in (
            "breaking", "latest", "today", "live", "bulletin", "headline", "news",
            "update", "updates",
            "ब्रेकिंग", "न्यूज़", "न्यूज", "ताज़ा", "ताजा", "खबर", "खबरें", "ख़बर", "ख़बरें",
            "समाचार", "लाइव", "अपडेट", "आज",
            "khabar", "khabre", "khabren", "taza", "taaza", "samachar", "aaj",
        )
    ):
        category, sources = "APPLICATION_DATA", ["api"]
    elif any(k in lowered for k in ("archive", "policy", "editorial", "previous coverage", "पिछले", "पुरानी", "yesterday", "कल")):
        category, sources = "INTERNAL_KNOWLEDGE", ["rag"]
    elif re.match(r"^(?:hi|hello|hey|namaste|namaskar|thanks|thank you|bye|explain|define|what is the meaning|नमस्ते|धन्यवाद)\b", lowered.strip()):
        category, sources = "GENERAL", []
    elif get_settings().rag_enabled:
        # Try RAG first for unmatched topics; evaluator/fallback router automatically checks API and Web if missing
        category, sources = "INTERNAL_KNOWLEDGE", ["rag"]
    else:
        category, sources = "GENERAL", []

    return {
        "query": raw_query,
        "rewritten_query": corrected_query,
        "detected_language": detected_lang,
        "category": category,
        "selected_sources": sources,
    }


async def source_router_node(state: AgentState) -> dict[str, Any]:
    """Pass-through coordination node that records routing intent for tracing."""
    return {"selected_sources": state.get("selected_sources") or []}


async def api_executor_node(
    state: AgentState,
    api_client: ExternalApiClient | None = None,
    tool_llm: Any | None = None,
    *,
    fast_api: bool = False,
) -> dict[str, Any]:
    """Execute allowlisted external API tools via LLM tool-calling or direct search fallback."""
    executed = list(dict.fromkeys([*(state.get("executed_sources") or []), "api"]))
    results = dict(state.get("source_results") or {})

    if api_client is None:
        results.setdefault("api", {"status": "pending_binding", "items": []})
        return {"source_results": {"api": results["api"]}, "executed_sources": executed}

    try:
        spec = api_client._registry.get(RSAMACHAR_SEARCH_API_NAME)
    except Exception as exc:
        return {
            "source_results": {"api": {"status": "error", "api": RSAMACHAR_SEARCH_API_NAME, "items": []}},
            "executed_sources": executed,
            "tool_errors": [
                {
                    "source": "api",
                    "code": getattr(exc, "code", "API_NOT_REGISTERED"),
                    "message": str(exc),
                    "retryable": False,
                }
            ],
        }

    if not spec.auth_token:
        return {
            "source_results": {"api": {"status": "disabled", "api": spec.name, "endpoint": spec.path, "items": []}},
            "executed_sources": executed,
            "tool_errors": [
                {
                    "source": "api",
                    "code": "API_NOT_CONFIGURED",
                    "message": "RSAMACHAR_API_TOKEN is not configured.",
                    "retryable": False,
                }
            ],
        }

    tools = [build_rsamachar_search_tool(api_client, tenant_id=state.get("tenant_id", ""))]
    tool_map = {t.name: t for t in tools}
    query = state.get("rewritten_query") or state.get("query", "")
    items: list[dict[str, Any]] = []
    new_errors: list[dict[str, Any]] = []

    has_history = bool(state.get("history"))
    use_fast_direct = tool_llm is None or (fast_api and not _is_contextual_followup(query, has_history))

    if use_fast_direct:
        # Parallel fast API lookup avoids wasting ~5-8s on LLM #1 when specific phrases miss
        candidates = _extract_search_candidates(query)
        primary_label = candidates[0] if candidates else None
        _emit_stage(
            "reading",
            f"Searching RSamachar for '{primary_label}'..." if primary_label else "Fetching latest RSamachar articles...",
        )
        try:
            if not candidates:
                res = await tools[0].ainvoke({"limit": 4, "offset": 0})
                items.append(res)
                _emit_stage("reading", f"Reading {len(res.get('articles') or [])} RSamachar article(s)...")
            else:
                outcomes = await asyncio.gather(
                    *(tools[0].ainvoke({"search": cand, "limit": 4, "offset": 0}) for cand in candidates),
                    return_exceptions=True,
                )
                chosen: dict[str, Any] | None = None
                first_exc: Exception | None = None
                for out in outcomes:
                    if isinstance(out, Exception):
                        first_exc = first_exc or out
                        continue
                    if out.get("articles"):
                        chosen = out
                        break
                if chosen is not None:
                    items.append(chosen)
                    _emit_stage("reading", f"Reading {len(chosen.get('articles') or [])} RSamachar article(s)...")
                elif first_exc is not None and all(isinstance(o, Exception) for o in outcomes):
                    raise first_exc
                elif tool_llm is None:
                    _emit_stage("reading", "No exact match — fetching latest articles...")
                    fallback_res = await tools[0].ainvoke({"limit": 4, "offset": 0})
                    items.append(fallback_res)
                    _emit_stage("reading", f"Reading {len(fallback_res.get('articles') or [])} RSamachar article(s)...")
                else:
                    _emit_stage("thinking", f"No exact match for '{primary_label}' — refining search with AI...")
                    use_fast_direct = False
        except Exception as exc:
            new_errors.append(
                {
                    "source": "api",
                    "code": getattr(exc, "code", "API_ERROR"),
                    "message": str(exc),
                    "retryable": False,
                }
            )

    if not use_fast_direct and tool_llm is not None and not new_errors:
        _emit_stage("thinking", "Choosing best RSamachar search...")
        llm_with_tools = tool_llm.bind_tools(tools)
        older_summary, recent_turns = build_conversation_context(
            state.get("history"),
            max_recent_pairs=2,
            max_chars_per_turn=400,
            max_summary_chars=400,
        )
        if older_summary or recent_turns:
            tool_input: Any = []
            if older_summary:
                tool_input.append(
                    SystemMessage(content=f"Earlier conversation summary:\n{older_summary}")
                )
            tool_input.extend(to_langchain_messages(recent_turns))
            tool_input.append(HumanMessage(content=query))
        else:
            tool_input = query
        try:
            ai_msg = await llm_with_tools.ainvoke(tool_input)
            valid_calls = [
                (tool_map[call["name"]], call.get("args") or {})
                for call in (getattr(ai_msg, "tool_calls", None) or [])
                if call.get("name") in tool_map
            ]
            if valid_calls:
                _emit_stage("reading", f"Running {len(valid_calls)} RSamachar search(es)...")
                outcomes = await asyncio.gather(
                    *(fn.ainvoke(args) for fn, args in valid_calls),
                    return_exceptions=True,
                )
                total_articles = 0
                for out in outcomes:
                    if isinstance(out, Exception):
                        new_errors.append(
                            {
                                "source": "api",
                                "code": getattr(out, "code", "API_ERROR"),
                                "message": str(out),
                                "retryable": False,
                            }
                        )
                    else:
                        items.append(out)
                        total_articles += len(out.get("articles") or [])
                if total_articles:
                    _emit_stage("reading", f"Reading {total_articles} RSamachar article(s)...")
        except Exception as exc:
            new_errors.append(
                {
                    "source": "api",
                    "code": getattr(exc, "code", "API_LLM_ERROR"),
                    "message": str(exc),
                    "retryable": False,
                }
            )

    status = "ok" if items else ("error" if new_errors else "empty")
    return {
        "source_results": {
            "api": {
                "status": status,
                "api": spec.name,
                "endpoint": spec.path,
                "items": items,
            }
        },
        "executed_sources": executed,
        "tool_errors": new_errors,
    }


async def database_retriever_node(state: AgentState) -> dict[str, Any]:
    """Query structured PostgreSQL tables via safe repositories (no raw LLM SQL)."""
    _emit_stage("reading", "Querying application database...")
    executed = list(dict.fromkeys([*(state.get("executed_sources") or []), "database"]))
    return {
        "source_results": {"database": {"status": "ready", "rows": []}},
        "executed_sources": executed,
    }


async def rag_retriever_node(state: AgentState) -> dict[str, Any]:
    """Retrieve tenant-scoped chunks from pgvector hybrid search when RAG is enabled."""
    executed = list(dict.fromkeys([*(state.get("executed_sources") or []), "rag"]))
    settings = get_settings()
    if not settings.rag_enabled:
        return {
            "source_results": {"rag": {"status": "disabled", "chunks": []}},
            "executed_sources": executed,
        }

    query = state.get("rewritten_query") or state.get("query", "")
    q_filters = extract_date_and_location(query)
    filter_tags = [t for t in (q_filters.location, q_filters.date_from) if t]
    if filter_tags:
        _emit_stage("reading", f"Searching RSamachar archive ({', '.join(filter_tags)})...")
    else:
        _emit_stage("reading", "Searching RSamachar vector archive...")
    try:
        from app.database.connection import AsyncSessionLocal
        from app.rag.vector_store import PgVectorStoreService

        service = PgVectorStoreService()
        date_fallback = False
        async with AsyncSessionLocal() as session:
            results = await service.retrieve(
                session=session,
                query=query,
                tenant_id=state.get("tenant_id") or settings.rag_default_tenant_id,
                user_id=state.get("user_id") or "anonymous",
                top_k=4,
                date_from=q_filters.date_from,
                date_to=q_filters.date_to,
                location=q_filters.location,
                location_terms=q_filters.location_terms,
            )
            # If strict date+location returned nothing, fetch closest stories for that location
            if not results and q_filters.date_from and q_filters.location:
                date_fallback = True
                _emit_stage("reading", f"No exact {q_filters.date_from} match — checking latest {q_filters.location} updates...")
                results = await service.retrieve(
                    session=session,
                    query=query,
                    tenant_id=state.get("tenant_id") or settings.rag_default_tenant_id,
                    user_id=state.get("user_id") or "anonymous",
                    top_k=4,
                    location=q_filters.location,
                    location_terms=q_filters.location_terms,
                )
        chunks = []
        seen_docs: set[int] = set()
        for r in results:
            if r.document_id in seen_docs:
                continue
            seen_docs.add(r.document_id)
            chunks.append(
                {
                    "chunk_id": r.chunk_id,
                    "document_id": r.document_id,
                    "title": r.title,
                    "source_type": r.source_type,
                    "page_number": r.page_number,
                    "content": r.content,
                    "score": r.score,
                    "retrieval_mode": r.retrieval_mode,
                    "metadata": r.metadata,
                }
            )
        _emit_stage("reading", f"Reading {len(chunks)} archive chunk(s)...")
        rag_payload: dict[str, Any] = {
            "status": "ok" if chunks else "empty",
            "chunks": chunks,
        }
        if date_fallback:
            rag_payload["date_fallback"] = True
            rag_payload["requested_date"] = q_filters.date_from
            rag_payload["requested_location"] = q_filters.location
        return {
            "source_results": {"rag": rag_payload},
            "executed_sources": executed,
        }
    except Exception as exc:
        return {
            "source_results": {"rag": {"status": "error", "chunks": []}},
            "executed_sources": executed,
            "tool_errors": [
                {
                    "source": "rag",
                    "code": getattr(exc, "code", "RAG_ERROR"),
                    "message": f"{type(exc).__name__}: {exc}",
                    "retryable": True,
                }
            ],
        }


from app.services.search_service import SearchService

_default_search_service = SearchService()


async def web_search_node(
    state: AgentState,
    search_service: SearchService | None = None,
) -> dict[str, Any]:
    """Query Tavily for public/external context and record errors cleanly on failure."""
    service = search_service or _default_search_service
    raw_query = state.get("rewritten_query") or state.get("query", "")
    search_query, time_range = _build_web_search_query(raw_query)
    executed = list(dict.fromkeys([*(state.get("executed_sources") or []), "web_search"]))
    _emit_stage("reading", f"Searching latest updates for '{raw_query[:48]}'...")

    if not service.is_enabled:
        return {
            "source_results": {"web_search": {"status": "disabled", "results": []}},
            "executed_sources": executed,
            "tool_errors": [
                {
                    "source": "web_search",
                    "code": "SEARCH_DISABLED",
                    "message": "TAVILY_API_KEY is not configured.",
                    "retryable": False,
                }
            ],
        }

    try:
        hits = await service.search(
            search_query,
            max_results=6,
            topic="news",
            time_range=time_range,
        )
        # Prefer news articles over YouTube vlogs / social posts when available
        news_hits = [
            h for h in hits if not any(dom in (h.url or "").lower() for dom in _LOW_QUALITY_WEB_DOMAINS)
        ]
        # When the query targets a specific location (e.g. "surat"), drop off-topic hits
        q_filters = extract_date_and_location(raw_query)
        if q_filters.location:
            loc_aliases = tuple(a.lower() for a in (q_filters.location_terms or (q_filters.location,)) if a)
            loc_hits = [
                h
                for h in (news_hits or hits)
                if any(
                    alias in f"{h.title} {h.content}".lower()
                    for alias in loc_aliases
                    if (not alias.isascii()) or len(alias) >= 4
                )
            ]
            selected_hits = loc_hits[:4]
        else:
            selected_hits = (news_hits or hits)[:4]
        _emit_stage("reading", f"Reading {len(selected_hits)} report(s)...")
        return {
            "source_results": {
                "web_search": {
                    "status": "ok",
                    "results": [
                        {
                            "title": h.title,
                            "url": h.url,
                            "content": _clean_web_snippet(h.content, max_chars=600),
                            "score": h.score,
                            "published_date": h.published_date,
                        }
                        for h in selected_hits
                    ],
                }
            },
            "executed_sources": executed,
        }
    except Exception as exc:
        return {
            "source_results": {"web_search": {"status": "error", "results": []}},
            "executed_sources": executed,
            "tool_errors": [
                {
                    "source": "web_search",
                    "code": "SEARCH_ERROR",
                    "message": str(exc),
                    "retryable": True,
                }
            ],
        }


class EvidenceAssessment(BaseModel):
    """Structured verdict returned by an LLM-based evidence grader."""

    sufficient: bool = Field(description="True only if retrieved context answers the query.")
    reason: str = Field(description="Brief explanation of why evidence is or is not sufficient.")


def _contributing_sources(source_results: dict[str, Any]) -> list[str]:
    """Return only sources that actually supplied non-empty evidence for the answer."""
    used: list[str] = []
    api_data = source_results.get("api") or {}
    if isinstance(api_data, dict):
        items = api_data.get("items") or []
        has_api_data = any(
            bool(it.get("articles")) if isinstance(it, dict) and "articles" in it else bool(it)
            for it in items
        )
        if has_api_data:
            used.append("api")
    db_data = source_results.get("database") or {}
    if isinstance(db_data, dict) and db_data.get("rows"):
        used.append("database")
    rag_data = source_results.get("rag") or {}
    if isinstance(rag_data, dict) and rag_data.get("chunks"):
        used.append("rag")
    web_data = source_results.get("web_search") or {}
    if isinstance(web_data, dict) and web_data.get("results"):
        used.append("web_search")
    return used


def _extract_citations(source_results: dict[str, Any]) -> list[dict[str, Any]]:
    """Build normalized citation objects from API, database, RAG, and web payloads."""
    citations: list[dict[str, Any]] = []

    # 1. External API payloads
    api_data = source_results.get("api") or {}
    if isinstance(api_data, dict) and api_data.get("items"):
        articles = _iter_api_articles(api_data)
        if articles:
            for article in articles:
                citations.append(
                    {
                        "source": "api",
                        "title": article.get("title") or "RSamachar Article",
                        "locator": article.get("full_url") or api_data.get("endpoint") or "api",
                    }
                )
        else:
            citations.append(
                {
                    "source": "api",
                    "title": api_data.get("api", "RSamachar External API"),
                    "locator": api_data.get("endpoint") or "api",
                }
            )

    # 2. Structured PostgreSQL rows
    db_data = source_results.get("database") or {}
    if isinstance(db_data, dict) and db_data.get("rows"):
        citations.append(
            {
                "source": "database",
                "title": "PostgreSQL Application Data",
                "locator": db_data.get("table") or "postgres",
            }
        )

    # 3. RAG chunks (pgvector)
    rag_data = source_results.get("rag") or {}
    for chunk in (rag_data.get("chunks") or []) if isinstance(rag_data, dict) else []:
        page = chunk.get("page_number")
        doc_id = chunk.get("document_id")
        locator = f"doc:{doc_id}" + (f"#page={page}" if page else "")
        citations.append(
            {
                "source": "rag",
                "title": chunk.get("title") or "Internal Knowledge Document",
                "locator": locator,
            }
        )

    # 4. Web search results (Tavily)
    web_data = source_results.get("web_search") or {}
    for hit in (web_data.get("results") or []) if isinstance(web_data, dict) else []:
        citations.append(
            {
                "source": "web_search",
                "title": hit.get("title") or hit.get("url", "Web Result"),
                "locator": hit.get("url"),
            }
        )

    return citations


def _format_evidence_block(
    source_results: dict[str, Any],
    *,
    date_from: str | None = None,
    date_to: str | None = None,
) -> str:
    """Format multi-source evidence into clearly labeled internal vs. external sections."""
    sections: list[str] = []

    api_data = source_results.get("api") or {}
    if isinstance(api_data, dict) and api_data.get("items"):
        raw_articles = _iter_api_articles(api_data)
        articles = _filter_api_articles_by_date(raw_articles, date_from=date_from, date_to=date_to)
        if articles:
            lines = []
            for a in articles:
                meta = f" [{a['category']}]" if a.get("category") else ""
                pub = f" ({a['published_label']})" if a.get("published_label") else ""
                body = a.get("content") or a.get("summary") or ""
                detail = f" — {body}" if body else ""
                url = f" ({a['full_url']})" if a.get("full_url") else ""
                lines.append(f"- {a.get('title', 'Untitled')}{meta}{pub}{detail}{url}")
            sections.append("[INTERNAL: EXTERNAL API]\n" + "\n".join(lines))
        elif not raw_articles:
            sections.append(f"[INTERNAL: EXTERNAL API]\n{api_data['items']}")

    db_data = source_results.get("database") or {}
    if isinstance(db_data, dict) and db_data.get("rows"):
        sections.append(f"[INTERNAL: DATABASE]\n{db_data['rows']}")

    rag_data = source_results.get("rag") or {}
    rag_chunks = (rag_data.get("chunks") or []) if isinstance(rag_data, dict) else []
    if rag_chunks:
        header = "[INTERNAL: RAG ARCHIVE]"
        if rag_data.get("date_fallback") and rag_data.get("requested_date"):
            loc = rag_data.get("requested_location") or "this topic"
            header = (
                f"[INTERNAL: RAG ARCHIVE — Note: no verified report exists for {rag_data['requested_date']} ({loc}); "
                "below are the closest available updates for that location. Mention this politely and use each story's actual date.]"
            )
        lines = []
        for c in rag_chunks:
            meta = c.get("metadata") or {}
            pub_date = meta.get("published_date") or ""
            pub_label = format_relative_time(meta.get("published_at")) or meta.get("published_label") or ""
            date_tag = f" ({pub_date}{', ' + pub_label if pub_label else ''})" if pub_date else (
                f" ({pub_label})" if pub_label else ""
            )
            lines.append(f"- {c.get('title', 'Doc')}{date_tag}: {c.get('content', '')}")
        sections.append(header + "\n" + "\n".join(lines))

    web_data = source_results.get("web_search") or {}
    web_hits = (web_data.get("results") or []) if isinstance(web_data, dict) else []
    if web_hits:
        # Omit external URLs so the LLM never emits third-party web links in prose
        formatted = "\n".join(
            f"- ({h.get('title', 'Report')}): {h.get('content', '')}"
            for h in web_hits
        )
        sections.append(f"[EXTERNAL: WEB SEARCH]\n{formatted}")

    return "\n\n".join(sections)


async def evidence_evaluator_node(
    state: AgentState,
    grader_llm: Any | None = None,
) -> dict[str, Any]:
    """Evaluate whether retrieved evidence answers the query without masking tool errors.

    When `grader_llm` is supplied, uses structured Pydantic output (`EvidenceAssessment`).
    Otherwise, applies deterministic presence/error checks suitable for offline testing.
    """
    category = state.get("category", "GENERAL")
    if category == "GENERAL":
        return {"evidence_sufficient": True, "evidence_reason": "General query needs no retrieval."}

    results = state.get("source_results") or {}
    errors = state.get("tool_errors") or []
    evidence_text = _format_evidence_block(results)
    _emit_stage("evaluating", "Checking retrieved sources...")

    if not evidence_text:
        reason = (
            f"Source error recorded ({errors[0].get('code', 'ERROR')})."
            if errors
            else "No relevant evidence retrieved from selected sources."
        )
        return {"evidence_sufficient": False, "evidence_reason": reason}

    # If local RAG missed the requested exact date (date_fallback=True), keep checking API & web_search
    executed = set(state.get("executed_sources") or [])
    rag_data = results.get("rag") or {}
    web_data = results.get("web_search") or {}
    has_web = isinstance(web_data, dict) and bool(web_data.get("results"))

    if (
        isinstance(rag_data, dict)
        and rag_data.get("date_fallback")
        and category in {"INTERNAL_KNOWLEDGE", "EXTERNAL_KNOWLEDGE"}
        and "web_search" not in executed
        and not has_web
    ):
        return {
            "evidence_sufficient": False,
            "evidence_reason": f"Exact date {rag_data.get('requested_date')} not found in RAG; checking other sources.",
        }

    # For public queries with a specific location or recency request, fall back to API/web_search
    # whenever internal results are unrelated or stale.
    if category in {"INTERNAL_KNOWLEDGE", "EXTERNAL_KNOWLEDGE"} and not has_web and "web_search" not in executed:
        query_text = state.get("rewritten_query") or state.get("query", "")
        q_filters = extract_date_and_location(query_text)
        rag_chunks = (rag_data.get("chunks") or []) if isinstance(rag_data, dict) else []
        api_articles = _iter_api_articles(results.get("api") or {}) if isinstance(results.get("api"), dict) else []

        if q_filters.location:
            loc_slug = q_filters.location.lower()
            loc_aliases = tuple(t.lower() for t in (q_filters.location_terms or (q_filters.location,)) if t)

            def _item_matches_location(title: str, meta: dict[str, Any]) -> bool:
                if str(meta.get("state_slug") or "").lower() == loc_slug:
                    return True
                if str(meta.get("city_slug") or "").lower() == loc_slug:
                    return True
                haystack = " ".join(
                    str(v or "") for v in (title, meta.get("state_name"), meta.get("city_name"))
                ).lower()
                return any(alias in haystack for alias in loc_aliases if (not alias.isascii()) or len(alias) >= 4)

            any_loc_match = any(
                _item_matches_location(str(c.get("title") or ""), c.get("metadata") or {}) for c in rag_chunks
            ) or any(
                _item_matches_location(str(a.get("title") or ""), a) for a in api_articles
            )
            if not any_loc_match:
                return {
                    "evidence_sufficient": False,
                    "evidence_reason": f"No retrieved articles matched location '{q_filters.location}'; checking other sources.",
                }

        if (q_filters.date_from or q_filters.date_to) and not rag_chunks and api_articles:
            date_matched = _filter_api_articles_by_date(
                api_articles,
                date_from=q_filters.date_from,
                date_to=q_filters.date_to,
            )
            if not date_matched:
                return {
                    "evidence_sufficient": False,
                    "evidence_reason": (
                        f"API articles did not match requested date ({q_filters.date_from or q_filters.date_to}); "
                        "checking other sources."
                    ),
                }

        wants_fresh = bool(_RECENCY_TRIGGER_RE.search(query_text))
        if wants_fresh and rag_chunks and not api_articles:
            from datetime import datetime, timedelta, timezone

            cutoff = (datetime.now(timezone(timedelta(hours=5, minutes=30))) - timedelta(days=2)).strftime("%Y-%m-%d")
            pub_dates = [
                str((c.get("metadata") or {}).get("published_date") or "")
                for c in rag_chunks
                if (c.get("metadata") or {}).get("published_date")
            ]
            if pub_dates and max(pub_dates) < cutoff:
                return {
                    "evidence_sufficient": False,
                    "evidence_reason": "RAG matches are older than 2 days for a latest/today query; checking live sources.",
                }

    # If live API returned articles only from fallback or web search has nothing yet, let fallback proceed
    if grader_llm is not None:
        structured = grader_llm.with_structured_output(EvidenceAssessment)
        verdict: EvidenceAssessment = await structured.ainvoke(
            f"User Query: {state.get('query', '')}\n\n"
            f"Retrieved Evidence:\n{evidence_text}\n\n"
            "Does this evidence sufficiently answer the user query?"
        )
        return {"evidence_sufficient": verdict.sufficient, "evidence_reason": verdict.reason}

    return {"evidence_sufficient": True, "evidence_reason": "Non-empty grounded evidence found."}


async def fallback_router_node(state: AgentState) -> dict[str, Any]:
    """Increment bounded fallback counter before routing to the next allowed source."""
    _emit_stage("fallback", "Checking fallback sources...")
    return {"fallback_count": state.get("fallback_count", 0) + 1}


async def response_generator_node(
    state: AgentState,
    generator_llm: Any | None = None,
) -> dict[str, Any]:
    """Generate a grounded final answer with citations, article cards, videos, and suggestions."""
    query = state.get("query", "")
    category = state.get("category", "GENERAL")
    results = state.get("source_results") or {}
    errors = state.get("tool_errors") or []
    executed = list(state.get("executed_sources") or [])
    sources_used = _contributing_sources(results)
    detected_lang = state.get("detected_language") or detect_language(query, override=state.get("language", "auto"))

    q_filters = extract_date_and_location(state.get("rewritten_query") or query)
    evidence_text = _format_evidence_block(
        results,
        date_from=q_filters.date_from,
        date_to=q_filters.date_to,
    )
    citations = _extract_citations(results)
    articles = _build_article_cards(
        results,
        date_from=q_filters.date_from,
        date_to=q_filters.date_to,
    )
    videos = _collect_videos(results)
    suggestions = build_suggestions(query, detected_lang, articles)  # type: ignore[arg-type]

    # Guardrail: never invent missing private/application data when retrieval failed
    can_answer_from_history = (
        generator_llm is not None
        and not errors
        and _is_contextual_followup(query, bool(state.get("history")))
    )
    if category in {"APPLICATION_DATA", "DATABASE_QUERY"} and not evidence_text and not can_answer_from_history:
        if errors:
            answer = (
                f"I could not retrieve the requested application data for '{query}' "
                f"because the source returned an error ({errors[0].get('code', 'ERROR')})."
            )
        else:
            answer = (
                f"I couldn't find any matching RSamachar articles for '{query}' right now. "
                "Try asking for today's breaking news, a state name, or another topic."
            )
        return {
            "final_response": answer,
            "sources_used": sources_used,
            "citations": citations,
            "articles": articles,
            "videos": videos,
            "suggestions": suggestions,
            "detected_language": detected_lang,
            "mode": "error" if errors else "empty",
            "messages": [AIMessage(content=answer)],
        }

    # Invoke the configured LLM when available
    if generator_llm is not None:
        lang_label = _LANG_LABELS.get(detected_lang, detected_lang)
        if articles:
            _emit_stage("generating", f"Generating {lang_label} summary from {len(articles)} article(s)...")
        elif category == "GENERAL" and state.get("history"):
            _emit_stage("generating", f"Preparing follow-up in {lang_label}...")
        else:
            _emit_stage("generating", f"Writing response in {lang_label}...")
        # For standalone queries with fresh retrieved evidence, omit prior chat turns so the LLM
        # never parrots an earlier unrelated answer (e.g. repeating Bigg Boss on a Surat query).
        include_history = bool(state.get("history")) and (
            not evidence_text or _is_contextual_followup(query, True)
        )
        if include_history:
            older_summary, recent_turns = build_conversation_context(
                state.get("history"),
                max_recent_pairs=2,
                max_chars_per_turn=1500,
                max_summary_chars=700,
            )
        else:
            older_summary, recent_turns = "", []

        system_prompt = build_generator_system_prompt(language_instruction(detected_lang))  # type: ignore[arg-type]
        if older_summary:
            system_prompt += (
                "\n\nEarlier conversation summary (context only; rely on retrieved sources for current facts):\n"
                f"{older_summary}"
            )
        llm_messages: list[Any] = [SystemMessage(content=system_prompt)]
        llm_messages.extend(to_langchain_messages(recent_turns))

        prompt_content = (
            f"Query: {query}\n\n"
            f"Facts:\n{evidence_text if evidence_text else 'Use the conversation history above (including the earlier conversation summary) to answer accurately. Do not invent new news facts beyond what is already in the conversation.'}"
        )
        llm_messages.append(HumanMessage(content=prompt_content))
        settings = get_settings()
        use_raw_anthropic_stream = (
            getattr(generator_llm, "disable_streaming", False) is True
            and settings.llm_provider.lower().strip() == "anthropic"
            and bool(settings.llm_api_key)
        )
        try:
            if use_raw_anthropic_stream:
                raw_msgs = [
                    {
                        "role": "user" if isinstance(m, HumanMessage) else "assistant",
                        "content": _extract_message_text(m.content),
                    }
                    for m in llm_messages
                    if not isinstance(m, SystemMessage)
                ]
                collected_parts: list[str] = []
                tail_buf = ""
                followup_started = False
                async for delta in stream_anthropic_raw(
                    system_prompt=system_prompt,
                    messages=raw_msgs,
                    settings=settings,
                ):
                    collected_parts.append(delta)
                    if followup_started:
                        continue
                    tail_buf += delta
                    # Strip complete `<Cite .../>` tags before streaming to the UI
                    tail_buf = _CITE_TAG_RE.sub("", tail_buf)
                    marker_match = _FOLLOWUPS_LINE_RE.search(tail_buf) or re.search(
                        r"(?:\*{1,2})?FOLLOWUPS?\s*(?:\*{1,2})?\s*:", tail_buf, re.IGNORECASE
                    )
                    if marker_match:
                        safe = _strip_internal_tags(tail_buf[: marker_match.start()])
                        if safe:
                            _emit_token(safe)
                        followup_started = True
                        tail_buf = ""
                    elif len(tail_buf) > 48 and "<Cite" not in tail_buf and "<cite" not in tail_buf:
                        flush = tail_buf[:-48]
                        tail_buf = tail_buf[-48:]
                        _emit_token(flush)
                if tail_buf and not followup_started:
                    final_tail = _strip_internal_tags(tail_buf)
                    cut = re.search(r"(?:\*{1,2})?FOLLOWUPS?\s*(?:\*{1,2})?\s*:", final_tail, re.IGNORECASE)
                    if cut:
                        final_tail = final_tail[: cut.start()]
                    if final_tail.strip():
                        _emit_token(final_tail)
                raw_answer = "".join(collected_parts)
            else:
                llm_reply = await generator_llm.ainvoke(llm_messages)
                raw_answer = _extract_message_text(llm_reply.content)

            answer, dynamic_followups = _split_answer_and_followups(raw_answer)
            if dynamic_followups:
                suggestions = dynamic_followups
            if not answer.strip():
                if articles:
                    lines = [f"Here are the latest updates related to '{query}':\n"]
                    for idx, a in enumerate(articles[:4], start=1):
                        lines.append(f"{idx}. **{a.get('title', 'Untitled')}**")
                        if a.get("summary"):
                            lines.append(f"   {a['summary']}")
                    answer = "\n".join(lines)
                    mode = "fallback-articles"
                else:
                    answer = f"I could not generate a complete answer for '{query}' right now. Please try again."
                    mode = "llm-empty"
            else:
                mode = "+".join(["llm", *sources_used]) if sources_used else "llm"
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("generator_llm failed: %s: %s", type(exc).__name__, str(exc)[:300])
            # Never leave the UI with an empty bubble when the LLM router returns 5xx/timeout
            if articles:
                lines = [f"Found {len(articles)} relevant story/stories (LLM unavailable: {type(exc).__name__}):\n"]
                for idx, a in enumerate(articles[:4], start=1):
                    lines.append(f"{idx}. **{a.get('title', 'Untitled')}**")
                    if a.get("summary"):
                        lines.append(f"   {a['summary']}")
                answer = "\n".join(lines)
                mode = "fallback-articles"
            else:
                answer = f"I could not generate a response right now because the LLM returned an error ({type(exc).__name__}). Please check LLM_MODEL in .env or try again."
                mode = "llm-error"
    elif category == "GENERAL":
        answer = f"General response prepared for: {query}"
        mode = "general"
    elif evidence_text:
        api_articles = _iter_api_articles(results.get("api") or {}) if isinstance(results.get("api"), dict) else []
        if api_articles:
            lines = [f"Found {len(api_articles)} article(s) from RSamachar API for '{query}':\n"]
            for idx, a in enumerate(api_articles, start=1):
                badge = " [BREAKING]" if a.get("is_breaking") else ""
                cat = f" ({a['category_name']})" if a.get("category_name") else ""
                lines.append(f"{idx}. **{a.get('title', 'Untitled')}**{badge}{cat}")
                if a.get("summary"):
                    lines.append(f"   {a['summary']}")
                if a.get("full_url"):
                    lines.append(f"   Link: {a['full_url']}")
            answer = "\n".join(lines)
            mode = "rsamachar-api"
        else:
            sources = ", ".join(sorted({c["source"] for c in citations})) or "retrieved sources"
            answer = f"Grounded answer for '{query}' based on: {sources}."
            mode = "+".join(sources_used) or "grounded"
    else:
        answer = f"I could not find sufficient verified information to answer '{query}'."
        mode = "empty"

    return {
        "final_response": answer,
        "sources_used": sources_used,
        "citations": citations,
        "articles": articles,
        "videos": videos,
        "suggestions": suggestions,
        "detected_language": detected_lang,
        "mode": mode,
        "messages": [AIMessage(content=answer)],
    }
