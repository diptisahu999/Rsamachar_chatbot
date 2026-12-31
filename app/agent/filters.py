"""Extract IST date ranges and Indian state/city location filters from user queries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_IST = timezone(timedelta(hours=5, minutes=30))

_TODAY_RE = re.compile(r"\b(today|todays|today's|aaj|aj)\b|(आज)", re.IGNORECASE)
_YESTERDAY_RE = re.compile(r"\b(yesterday|kal)\b|(कल)", re.IGNORECASE)
_DAY_BEFORE_YESTERDAY_RE = re.compile(r"\b(day\s+before\s+yesterday|parso|parson)\b|(परसों)", re.IGNORECASE)
_TARIKH_RE = re.compile(r"\b([1-9]|[12]\d|3[01])\s*(?:tarikh|tareekh|taarikh)\b|([1-9]|[12]\d|3[01])\s*(?:तारीख|तारीख़)", re.IGNORECASE)

_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "जनवरी": 1,
    "feb": 2, "february": 2, "फरवरी": 2, "फ़रवरी": 2,
    "mar": 3, "march": 3, "मार्च": 3,
    "apr": 4, "april": 4, "अप्रैल": 4,
    "may": 5, "मई": 5,
    "jun": 6, "june": 6, "जून": 6,
    "jul": 7, "july": 7, "जुलाई": 7,
    "aug": 8, "august": 8, "अगस्त": 8,
    "sep": 9, "sept": 9, "september": 9, "सितंबर": 9, "सितम्बर": 9,
    "oct": 10, "october": 10, "अक्टूबर": 10, "अक्तूबर": 10,
    "nov": 11, "november": 11, "नवंबर": 11, "नवम्बर": 11,
    "dec": 12, "december": 12, "दिसंबर": 12, "दिसम्बर": 12,
}
_MONTH_NAMES_RE = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_EXPLICIT_DATE_RE = re.compile(
    rf"\b([1-9]|[12]\d|3[01])\s*({_MONTH_NAMES_RE})(?:\s+(20\d{{2}}))?",
    re.IGNORECASE,
)


def _safe_date_str(year: int, month: int, day: int) -> str | None:
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None

# Maps English / Hinglish / Hindi aliases to canonical `states.slug` / `cities.slug` values
_LOCATION_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("delhi", ("delhi", "new delhi", "दिल्ली", "नई दिल्ली", "ncr")),
    ("gujarat", ("gujarat", "गुजरात")),
    ("uttar-pradesh", ("uttar pradesh", "up", "यूपी", "उत्तर प्रदेश")),
    ("maharashtra", ("maharashtra", "महाराष्ट्र")),
    ("bihar", ("bihar", "बिहार")),
    ("goa", ("goa", "गोवा")),
    ("rajasthan", ("rajasthan", "राजस्थान")),
    ("madhya-pradesh", ("madhya pradesh", "mp", "मध्य प्रदेश")),
    ("west-bengal", ("west bengal", "bengal", "बंगाल", "पश्चिम बंगाल")),
    ("punjab", ("punjab", "पंजाब")),
    ("haryana", ("haryana", "हरियाणा")),
    ("tamil-nadu", ("tamil nadu", "तमिलनाडु")),
    ("karnataka", ("karnataka", "कर्नाटक")),
    ("kerala", ("kerala", "केरल")),
    ("surat", ("surat", "सूरत")),
    ("ahmedabad", ("ahmedabad", "अहमदाबाद")),
    ("mumbai", ("mumbai", "मुंबई")),
    ("lucknow", ("lucknow", "लखनऊ")),
    ("patna", ("patna", "पटना")),
    ("jaipur", ("jaipur", "जयपुर")),
    ("kolkata", ("kolkata", "कोलकाता")),
    ("bhopal", ("bhopal", "भोपाल")),
    ("varanasi", ("varanasi", "kashi", "वाराणसी", "काशी")),
)


@dataclass(frozen=True)
class QueryFilters:
    date_from: str | None = None
    date_to: str | None = None
    location: str | None = None
    location_terms: tuple[str, ...] = ()


def extract_date_and_location(query: str, *, now_ist: datetime | None = None) -> QueryFilters:
    """Parse relative dates ('aaj'/'kal'/'yesterday') and Indian locations in <1ms."""
    text = (query or "").strip()
    if not text:
        return QueryFilters()

    now = now_ist or datetime.now(_IST)
    date_from: str | None = None
    date_to: str | None = None

    if _DAY_BEFORE_YESTERDAY_RE.search(text):
        dby = (now - timedelta(days=2)).strftime("%Y-%m-%d")
        date_from = dby
        date_to = dby
    elif _YESTERDAY_RE.search(text):
        yday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        date_from = yday
        date_to = yday
    elif _TODAY_RE.search(text):
        today = now.strftime("%Y-%m-%d")
        date_from = today
        date_to = today
    else:
        exp_match = _EXPLICIT_DATE_RE.search(text)
        if exp_match:
            day = int(exp_match.group(1))
            month = _MONTH_MAP.get(exp_match.group(2).lower())
            year = int(exp_match.group(3)) if exp_match.group(3) else now.year
            if month:
                if not exp_match.group(3) and (month, day) > (now.month, now.day):
                    year -= 1
                parsed = _safe_date_str(year, month, day)
                if parsed:
                    date_from = parsed
                    date_to = parsed
        else:
            tarikh_match = _TARIKH_RE.search(text)
            if tarikh_match:
                day = int(tarikh_match.group(1) or tarikh_match.group(2))
                year, month = now.year, now.month
                if day > now.day:
                    month -= 1
                    if month == 0:
                        month = 12
                        year -= 1
                parsed = _safe_date_str(year, month, day)
                if parsed:
                    date_from = parsed
                    date_to = parsed

    lowered = text.lower()
    location: str | None = None
    location_terms: tuple[str, ...] = ()
    for slug, aliases in _LOCATION_ALIASES:
        for alias in aliases:
            if alias.isascii():
                if re.search(rf"\b{re.escape(alias)}\b", lowered):
                    location = slug
                    location_terms = aliases
                    break
            elif alias in text:
                location = slug
                location_terms = aliases
                break
        if location:
            break

    return QueryFilters(
        date_from=date_from,
        date_to=date_to,
        location=location,
        location_terms=location_terms,
    )
