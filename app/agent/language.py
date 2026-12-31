"""Lightweight language detection and follow-up suggestion helpers (hi / en / hinglish)."""

from __future__ import annotations

import re
from typing import Any, Literal

LanguageCode = Literal["hi", "en", "hinglish"]

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_WORD_RE = re.compile(r"[a-zA-Z]+")
_TARGET_LANG_RE = re.compile(
    r"\b(?:in|into|to)\s+(hindi|english|hinglish)\b|(हिंदी\s*में|हिन्दी\s*में)",
    re.IGNORECASE,
)

_HINGLISH_MARKERS = {
    "kya", "kaun", "kab", "kahan", "kaise", "kyu", "kyun", "kitna", "kitne", "kitni",
    "batao", "bataye", "bataiye", "dikhao", "hai", "hain", "h", "hua", "hui", "mein",
    "ki", "ka", "ke",
    "khabar", "khabre", "khabren", "samachar", "taza", "taaza", "aaj", "aj", "kal",
    "jeeta", "jita", "raha", "rahi", "rahe", "milega", "milegi", "karo", "baare", "bare",
    "siyasat", "manoranjan", "desh", "kanoon", "sansad", "sarkar", "chunav",
    "naya", "nayi", "naye", "kuch", "koi", "sabse", "kaunsa", "kaunsi",
    "muje", "mujhe", "chahiye", "abhi", "chal", "wala", "wali", "wale",
}


def detect_language(text: str, override: str = "auto") -> LanguageCode:
    """Detect Hindi (Devanagari), Hinglish (Roman Hindi), or English from a user query."""
    norm = (override or "auto").strip().lower()
    if norm in {"hi", "en", "hinglish"}:
        return norm  # type: ignore[return-value]

    # Honor explicit target-language instructions like "Translate that into Hindi"
    target_match = _TARGET_LANG_RE.search(text or "")
    if target_match:
        matched_lang = (target_match.group(1) or "").lower()
        if matched_lang == "english":
            return "en"
        if matched_lang == "hinglish":
            return "hinglish"
        return "hi"

    if _DEVANAGARI_RE.search(text or ""):
        return "hi"

    words = {w.lower() for w in _WORD_RE.findall(text or "")}
    if words & _HINGLISH_MARKERS:
        return "hinglish"

    return "en"


def language_instruction(language: LanguageCode) -> str:
    """Return the system-prompt directive matching the target reply language."""
    return {
        "hi": "Reply strictly in clear, natural Hindi (Devanagari script), even if the retrieved context is in English.",
        "hinglish": "Reply strictly in natural, friendly Hinglish (Hindi written in Roman/Latin script), even if the retrieved context is in Hindi or English.",
        "en": "Reply strictly in clear, concise English, even if the retrieved context/articles are in Hindi.",
    }[language]


def build_suggestions(
    query: str,
    language: LanguageCode,
    articles: list[dict[str, Any]] | None = None,
    limit: int = 4,
) -> list[str]:
    """Generate short, clickable follow-up prompts grounded in retrieved articles."""
    suggestions: list[str] = []
    categories: list[str] = []
    _GENERIC_CATEGORIES = {"समाचार", "news", "archive", "web search"}
    for art in articles or []:
        cat = art.get("category_name") or art.get("category")
        if (
            isinstance(cat, str)
            and cat.strip()
            and cat.strip().lower() not in _GENERIC_CATEGORIES
            and cat not in categories
        ):
            categories.append(cat.strip())

    if language == "hi":
        base = ["ब्रेकिंग न्यूज़ क्या है?", "ताज़ा खबरें दिखाओ"]
        for cat in categories[:2]:
            base.append(f"{cat} की और खबरें दिखाओ")
    elif language == "hinglish":
        base = ["Aaj ki breaking news kya hai?", "Latest updates dikhao"]
        for cat in categories[:2]:
            base.append(f"{cat} ki aur khabren batao")
    else:
        base = ["Show breaking news bulletins", "Latest RSamachar headlines"]
        for cat in categories[:2]:
            base.append(f"More updates on {cat}")

    q_lower = (query or "").strip().lower()
    for item in base:
        if item.lower() != q_lower and item not in suggestions:
            suggestions.append(item)
        if len(suggestions) >= limit:
            break
    return suggestions
