"""Lightweight, zero-latency typo correction for English and Hinglish news queries."""

from __future__ import annotations

import difflib
import re

# High-frequency news, sports, Hinglish, and Indian location terms
_VOCAB: tuple[str, ...] = (
    # English news & general
    "breaking", "latest", "headline", "headlines", "news", "today", "todays",
    "yesterday", "update", "updates", "bulletin", "bulletins", "live", "report",
    "reports", "accident", "accidents", "election", "elections", "parliament",
    "budget", "police", "murder", "weather", "rain", "hailstorm", "snowfall",
    "market", "markets", "sensex", "nifty", "gold", "silver", "business",
    "politics", "political", "national", "international", "entertainment",
    "religion", "sports", "cricket", "match", "matches", "score", "scores",
    "schedule", "winner", "trophy", "series", "football", "world", "india",
    "indian", "government", "minister", "supreme", "court", "school", "schools",
    "railway", "train", "trains", "flight", "flights", "airport", "health",
    "education", "economy", "bank", "banking", "share", "stock", "stocks",
    "december", "november", "october", "september", "august", "july", "june",
    "april", "march", "february", "january", "archive", "policy", "editorial",
    "summary", "summarize", "translate", "english", "hindi", "hinglish",
    "show", "tell", "give", "fetch", "find", "about", "what", "which", "when",
    "where", "detail", "details", "story", "stories", "article", "articles",
    "video", "videos", "more", "previous", "second", "first", "third",
    # Hinglish
    "khabar", "khabre", "khabren", "samachar", "taza", "taaza", "tarikh",
    "tareekh", "batao", "bataye", "dikhao", "chahiye", "kaun", "kaise", "kahan",
    "kitna", "kitne", "siyasat", "manoranjan", "bharat", "duniya", "mausam",
    "chunav", "sansad", "sarkar", "hadsa", "durghatna", "mahina", "mahine",
    "pichla", "pichli", "pichle", "purani", "purana", "kuch", "sabse", "kaunsa",
    "kaunsi", "mujhe", "muje", "bhi", "aur", "nahi", "hain", "raha", "rahi",
    "jeeta", "jeeti", "jita", "har", "baar", "baare", "bare", "dekho", "sunao",
    # Indian states & major cities
    "delhi", "gujarat", "maharashtra", "bihar", "uttar", "pradesh", "rajasthan",
    "madhya", "bengal", "punjab", "haryana", "kerala", "karnataka", "tamil",
    "nadu", "assam", "manipur", "odisha", "jharkhand", "chhattisgarh",
    "uttarakhand", "himachal", "telangana", "andhra", "kashmir", "jammu",
    "surat", "ahmedabad", "mumbai", "lucknow", "patna", "jaipur", "kolkata",
    "bhopal", "varanasi", "kashi", "gurugram", "gurgaon", "noida", "pune",
    "chennai", "hyderabad", "bengaluru", "bangalore", "indore", "kanpur",
    "agra", "nagpur", "nalanda", "bhojpur", "buxar", "gaya", "muzaffarpur",
    "bhagalpur", "vapi", "rajkot", "vadodara", "gandhinagar", "dehradun",
)
_VOCAB_SET: frozenset[str] = frozenset(_VOCAB)

# Direct fast fixes for short or very common typos that fuzzy matching skips
_EXPLICIT_FIXES: dict[str, str] = {
    "mtch": "match",
    "mch": "match",
    "brking": "breaking",
    "braking": "breaking",
    "brenking": "breaking",
    "breking": "breaking",
    "brekng": "breaking",
    "nws": "news",
    "newws": "news",
    "tody": "today",
    "tdy": "today",
    "todys": "today",
    "yestday": "yesterday",
    "yestrday": "yesterday",
    "ystrday": "yesterday",
    "gujrat": "gujarat",
    "gujrath": "gujarat",
    "dilli": "delhi",
    "dehli": "delhi",
    "deli": "delhi",
    "mubai": "mumbai",
    "mumbi": "mumbai",
    "bangal": "bengal",
    "maharastra": "maharashtra",
    "rajsthan": "rajasthan",
    "criket": "cricket",
    "crickte": "cricket",
    "crickt": "cricket",
    "wether": "weather",
    "weathr": "weather",
    "acident": "accident",
    "accidnt": "accident",
    "axident": "accident",
    "upadte": "update",
    "udate": "update",
    "updt": "update",
    "hedline": "headline",
    "headlin": "headline",
    "hedlines": "headlines",
    "khabr": "khabar",
    "khbar": "khabar",
    "khabrn": "khabren",
    "samchar": "samachar",
    "smachar": "samachar",
    "tarik": "tarikh",
    "tarek": "tarikh",
    "chahie": "chahiye",
    "chaiye": "chahiye",
    "btao": "batao",
    "dikao": "dikhao",
    "dikha": "dikhao",
    "aj": "aaj",
    "scors": "scores",
    "scor": "score",
    "electon": "election",
    "parlament": "parliament",
    "govrnment": "government",
    "goverment": "government",
    "poltics": "politics",
    "bussiness": "business",
    "buisness": "business",
}

# Common short/non-domain words that must never be rewritten into vocab terms
_PROTECTED_WORDS: frozenset[str] = frozenset({
    "new", "old", "big", "top", "hot", "win", "won", "loss", "lost", "end",
    "run", "runs", "out", "all", "and", "are", "but", "can", "did", "does",
    "for", "from", "get", "has", "have", "her", "him", "his", "how", "its",
    "just", "last", "like", "make", "many", "may", "most", "much", "need",
    "next", "not", "now", "off", "one", "only", "our", "over", "own", "part",
    "past", "play", "post", "real", "said", "same", "say", "says", "see",
    "set", "she", "some", "take", "team", "than", "that", "the", "them",
    "then", "there", "they", "this", "time", "two", "use", "very", "want",
    "was", "way", "week", "were", "who", "whom", "why", "will", "with",
    "year", "you", "your", "mean", "means", "into", "list", "plan", "rate",
    "fees", "fee", "tax", "ban", "bill", "case", "city", "data", "date",
    "day", "days", "dead", "died", "dies", "fire", "flood", "game", "girl",
    "high", "home", "hour", "jail", "king", "law", "laws", "life", "line",
    "link", "loan", "loss", "made", "main", "man", "men", "name", "near",
    "open", "paid", "park", "pay", "peak", "poll", "port", "post", "poor",
    "rise", "road", "role", "rule", "safe", "sale", "seat", "seen", "sell",
    "sent", "ship", "shot", "show", "side", "sign", "site", "size", "slow",
    "snow", "sold", "soon", "stay", "step", "stop", "sure", "talk", "tall",
    "test", "text", "told", "took", "town", "true", "turn", "type", "unit",
    "view", "vote", "wait", "walk", "wall", "war", "warm", "wash", "west",
    "wide", "wife", "wild", "wind", "word", "work", "zero", "zone",
    # Common Hinglish short tokens
    "hai", "tha", "thi", "the", "par", "koi", "kya", "mat", "woh", "yeh",
    "hum", "tum", "aap", "kis", "jis", "sab", "kab", "jab", "tab", "abhi",
    "ek", "do", "teen", "char", "paanch",
})

_TOKEN_RE = re.compile(r"[A-Za-z]+")
_NEW_AS_NEWS_RE = re.compile(
    r"(?<!\bnew\s)\b(today|todays|today's|yesterday|aaj|kal|breaking|latest|ki|ka|ke|delhi|bihar|gujarat|up|mp|goa|mumbai|accident|cricket|sports|weather|business|politics)\s+new\b(?!\s+(?:delhi|york|year|car|bus|train|rule|law|plan|policy|bill|scheme|minister|chief|pm|cm))",
    re.IGNORECASE,
)


def normalize_query_typos(query: str) -> str:
    """Correct common English/Hinglish news typos in <1ms without calling an LLM."""
    text = (query or "").strip()
    if not text:
        return text

    def _replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        low = word.lower()
        if low in _VOCAB_SET or low in _PROTECTED_WORDS:
            return word
        if low in _EXPLICIT_FIXES:
            fixed = _EXPLICIT_FIXES[low]
            return fixed.capitalize() if word[0].isupper() else fixed
        # Fuzzy-match only words long enough to avoid mangling brands/acronyms/short words
        if len(low) >= 5:
            candidates = difflib.get_close_matches(low, _VOCAB, n=1, cutoff=0.8)
            if candidates:
                fixed = candidates[0]
                return fixed.capitalize() if word[0].isupper() else fixed
        return word

    # Fix word-level typos first so patterns like "acident new" -> "accident new" -> "accident news" catch cleanly
    word_fixed = _TOKEN_RE.sub(_replace_word, text)
    # Fix context-clear "new" -> "news" (e.g. "today new", "kal ki new", "accident news")
    # while preserving phrases like "New Delhi", "New Year", "new car"
    return _NEW_AS_NEWS_RE.sub(lambda m: f"{m.group(1)} news", word_fixed)
