"""Multilingual (Hindi, English, Hinglish) search and response engine for Rsamachar."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from app.models import Article, ArticleCard

LanguageCode = Literal["hi", "en", "hinglish"]

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)

# Devanagari to Latin phonetic mapping for Hinglish cross-script matching.
_INDEPENDENT_VOWELS = {
    "अ": "a",
    "आ": "a",
    "इ": "i",
    "ई": "i",
    "उ": "u",
    "ऊ": "u",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
    "ऍ": "e",
}

_MATRAS = {
    "ा": "a",
    "ि": "i",
    "ी": "i",
    "ु": "u",
    "ू": "u",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॉ": "o",
    "ॅ": "e",
}

_CONSONANTS = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    "क़": "q",
    "ख़": "kh",
    "ग़": "gh",
    "ज़": "z",
    "ड़": "d",
    "ढ़": "dh",
    "फ़": "f",
    "य़": "y",
}

_NUKTA_MAP = {
    "क": "q",
    "ख": "kh",
    "ग": "gh",
    "ज": "z",
    "ड": "d",
    "ढ": "dh",
    "फ": "f",
    "य": "y",
}

_STOPWORDS = {
    # English
    "the", "is", "are", "was", "were", "what", "which", "who", "whom", "whose", "when", "where",
    "why", "how", "about", "tell", "me", "give", "show", "find", "news", "latest", "today",
    "a", "an", "in", "on", "at", "for", "of", "to", "from", "with", "by", "and", "or", "any",
    "please", "can", "you", "do", "does", "did", "have", "has", "article", "articles", "update",
    "updates", "headline", "headlines", "new", "stay",
    # Hinglish
    "kya", "kaun", "kab", "kahan", "kaise", "kyu", "kyun", "kitna", "kitne", "kitni", "batao",
    "bataye", "bataiye", "dikhao", "dikhaye", "sunao", "hai", "hain", "tha", "the", "thi", "hua",
    "hui", "hue", "mein", "me", "par", "pe", "ko", "ka", "ki", "ke", "se", "aur", "ya", "koi",
    "khabar", "khabre", "khabren", "samachar", "aaj", "taza", "taaza", "baare", "bare", "wala",
    "wali", "wale", "mile", "mila", "mili", "huaa", "nayi", "naya", "naye",
    # Hindi
    "क्या", "कौन", "कब", "कहाँ", "कहां", "कैसे", "क्यों", "कितना", "कितने", "कितनी", "बताओ",
    "बताएं", "बताइए", "दिखाओ", "है", "हैं", "था", "थे", "थी", "हुआ", "हुई", "हुए", "में", "पर",
    "को", "का", "की", "के", "से", "और", "या", "कोई", "खबर", "खबरें", "समाचार", "आज", "ताजा",
    "ताज़ा", "बारे", "वाला", "वाली", "वाले", "पर", "ने", "लिए", "इस", "उस", "से", "तथा",
}

_HINGLISH_MARKERS = {
    "kya", "kaun", "kab", "kahan", "kaise", "kyun", "kyu", "kitna", "kitne", "kitni", "batao",
    "bataye", "bataiye", "dikhao", "hai", "hain", "hua", "hui", "mein", "khabar", "khabre",
    "khabren", "samachar", "taza", "taaza", "aaj", "jeeta", "jita", "chala", "chali", "raha",
    "rahi", "rahe", "milega", "milegi", "karo", "baare", "siyasat", "manoranjan", "desh",
    "kanoon", "kanun", "sansad", "sarkar", "chunav",
}

# Bilingual and Hinglish concept expansion dictionary.
_CONCEPT_EXPANSIONS: dict[str, list[str]] = {
    "train": ["ट्रेन", "रेलवे", "रेल", "अमृत भारत", "train", "railway"],
    "trains": ["ट्रेन", "रेलवे", "रेल", "अमृत भारत", "train", "railway"],
    "railway": ["रेलवे", "ट्रेन", "रेल", "अमृत भारत", "रेल मंत्री"],
    "rail": ["रेलवे", "ट्रेन", "रेल"],
    "bihar": ["बिहार", "भागलपुर", "हाजीपुर", "bihar"],
    "gujarat": ["गुजरात", "भुज", "सूरत", "gujarat"],
    "surat": ["सूरत", "हीरे", "diamond"],
    "diamond": ["हीरे", "सूरत"],
    "diamonds": ["हीरे", "सूरत"],
    "agra": ["आगरा", "जूते", "shoes"],
    "shoes": ["जूते", "फुटवियर", "आगरा"],
    "trade": ["व्यापार", "ट्रेड", "समझौते", "निर्यात", "export"],
    "export": ["निर्यात", "व्यापार", "कारोबार"],
    "modi": ["मोदी", "प्रधानमंत्री", "नरेंद्र मोदी"],
    "pm": ["प्रधानमंत्री", "मोदी", "पीएम"],
    "women": ["महिला", "नारी", "महिलाओं"],
    "woman": ["महिला", "नारी", "पत्नी"],
    "nari": ["नारी", "महिला"],
    "reservation": ["आरक्षण"],
    "bigg": ["बिग बॉस", "bigg boss"],
    "big": ["बिग बॉस", "बड़ा"],
    "boss": ["बिग बॉस"],
    "winner": ["विजेता", "जीत", "जीती", "जीता", "ट्रॉफी"],
    "win": ["विजेता", "जीत", "जीती", "जीता"],
    "won": ["विजेता", "जीत", "जीती", "जीता"],
    "jeeta": ["जीती", "जीता", "विजेता", "जीत"],
    "jita": ["जीती", "जीता", "विजेता", "जीत"],
    "trophy": ["ट्रॉफी", "विजेता"],
    "prize": ["प्राइज", "लाख", "रुपये"],
    "money": ["रुपये", "पैसे", "पैसा", "लाख", "करोड़", "प्राइज"],
    "salman": ["सलमान"],
    "parliament": ["संसद", "शीतकालीन", "सत्र", "विधेयक", "बिल"],
    "sansad": ["संसद", "शीतकालीन", "सत्र", "बिल"],
    "winter": ["शीतकालीन"],
    "session": ["सत्र", "शीतकालीन"],
    "bill": ["बिल", "विधेयक"],
    "bills": ["बिल", "विधेयक"],
    "opposition": ["विपक्ष", "विपक्षी", "कांग्रेस", "राहुल"],
    "stock": ["शेयर", "बाजार", "सेंसेक्स", "निफ्टी"],
    "market": ["बाजार", "शेयर", "सेंसेक्स", "निफ्टी"],
    "share": ["शेयर", "बाजार", "सेंसेक्स", "निफ्टी"],
    "sensex": ["सेंसेक्स", "निफ्टी", "शेयर"],
    "nifty": ["निफ्टी", "सेंसेक्स", "शेयर"],
    "akhilesh": ["अखिलेश", "सपा", "अयोध्या"],
    "ram": ["राम", "अयोध्या"],
    "mandir": ["मंदिर", "रामलला", "अयोध्या"],
    "temple": ["मंदिर", "रामलला", "अयोध्या"],
    "ayodhya": ["अयोध्या", "राम"],
    "cyber": ["साइबर", "धोखाधड़ी", "सेंधमारी"],
    "fraud": ["धोखाधड़ी", "सेंधमारी", "ठगी", "साइबर"],
    "scam": ["धोखाधड़ी", "सेंधमारी", "ठगी"],
    "bank": ["बैंक", "खाते", "खातों"],
    "bcci": ["bcci", "बीसीसीआई"],
    "pune": ["पुणे"],
    "court": ["कोर्ट", "अदालत", "फैसला"],
    "high": ["हाई"],
    "verdict": ["फैसला", "आदेश", "निर्णय"],
    "calcutta": ["कलकत्ता", "हाई कोर्ट"],
    "kolkata": ["कलकत्ता", "हाई कोर्ट"],
    "divorce": ["तलाक", "वैवाहिक", "पत्नी", "पति"],
    "talak": ["तलाक", "वैवाहिक"],
    "wife": ["पत्नी", "महिला", "वैवाहिक"],
    "husband": ["पति", "वैवाहिक"],
    "patni": ["पत्नी"],
    "pati": ["पति"],
    "ghar": ["घर", "फ्लैट"],
    "home": ["घर", "फ्लैट", "वैवाहिक"],
    "house": ["घर", "फ्लैट"],
    "gold": ["सोना", "सोने", "गोल्ड", "gold"],
    "silver": ["चांदी", "चाँदी", "सिल्वर", "silver"],
    "petrol": ["पेट्रोल", "petrol"],
    "diesel": ["डीजल", "diesel"],
    "national": ["राष्ट्रीय", "देश", "भारत"],
    "rashtriya": ["राष्ट्रीय"],
    "international": ["अंतरराष्ट्रीय", "दुनिया", "विदेश", "international"],
    "antarrashtriya": ["अंतरराष्ट्रीय", "विदेश"],
    "sports": ["खेल", "क्रिकेट", "मैच", "टीम", "sports", "cricket"],
    "sport": ["खेल", "क्रिकेट", "मैच"],
    "khel": ["खेल", "क्रिकेट", "मैच", "sports", "cricket"],
    "cricket": ["क्रिकेट", "मैच", "टीम", "खेल", "cricket"],
    "entertainment": ["मनोरंजन", "शो", "बिग बॉस", "फिल्म"],
    "manoranjan": ["मनोरंजन", "फिल्म", "शो"],
    "politics": ["सियासत", "राजनीति", "चुनाव", "संसद"],
    "siyasat": ["सियासत", "राजनीति"],
    "business": ["बिजनेस", "कारोबार", "बाजार", "व्यापार"],
    "crime": ["क्राइम-कानून", "पुलिस", "एफआईआर", "धोखाधड़ी", "कोर्ट"],
    "kanun": ["क्राइम-कानून", "कानून", "कोर्ट"],
    "kanoon": ["क्राइम-कानून", "कानून", "कोर्ट"],
    "dharm": ["धर्म-समाज", "धर्म"],
    "lifestyle": ["लाइफस्टाइल", "सेहत"],
    "police": ["पुलिस"],
    "breaking": ["ब्रेकिंग"],
    "live": ["लाइव", "live"],
    # Hindi -> English / Hinglish reverse triggers for English queries
    "रेलवे": ["railway", "train"],
    "ट्रेन": ["train", "railway"],
    "संसद": ["parliament", "sansad"],
    "शेयर": ["stock", "share", "market"],
    "सेंसेक्स": ["sensex", "market"],
    "निफ्टी": ["nifty", "market"],
    "तलाक": ["divorce", "court"],
    "साइबर": ["cyber", "fraud"],
    "व्यापार": ["trade", "business", "export"],
    "बिग": ["bigg", "boss"],
}

_CATEGORY_ALIASES: dict[str, str] = {
    "national": "national",
    "rashtriya": "national",
    "राष्ट्रीय": "national",
    "desh": "national",
    "india": "national",
    "international": "international",
    "antarrashtriya": "international",
    "अंतरराष्ट्रीय": "international",
    "world": "international",
    "sports": "sports",
    "sport": "sports",
    "khel": "sports",
    "खेल": "sports",
    "entertainment": "entertainment",
    "manoranjan": "entertainment",
    "मनोरंजन": "entertainment",
    "bollywood": "entertainment",
    "politics": "politics",
    "siyasat": "politics",
    "सियासत": "politics",
    "rajniti": "politics",
    "राजनीति": "politics",
    "business": "business",
    "बिजनेस": "business",
    "vyapar": "business",
    "व्यापार": "business",
    "market": "business",
    "crime": "crime-kanun",
    "crime-kanun": "crime-kanun",
    "kanun": "crime-kanun",
    "kanoon": "crime-kanun",
    "क्राइम": "crime-kanun",
    "कानून": "crime-kanun",
    "क्राइम-कानून": "crime-kanun",
    "dharm": "dharm-samaj",
    "dharm-samaj": "dharm-samaj",
    "धर्म": "dharm-samaj",
    "धर्म-समाज": "dharm-samaj",
    "lifestyle": "lifestyle",
    "लाइफस्टाइल": "lifestyle",
}

CATEGORY_DISPLAY_NAMES: dict[str, str] = {
    "national": "राष्ट्रीय",
    "international": "अंतरराष्ट्रीय",
    "sports": "खेल",
    "entertainment": "मनोरंजन",
    "politics": "सियासत",
    "business": "बिजनेस",
    "crime-kanun": "क्राइम-कानून",
    "dharm-samaj": "धर्म-समाज",
    "lifestyle": "लाइफस्टाइल",
}


def romanize_devanagari(text: str) -> str:
    """Convert Devanagari words into normalized ASCII Hinglish for cross-script matching."""
    if not text:
        return ""

    out: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        if ch in _INDEPENDENT_VOWELS:
            out.append(_INDEPENDENT_VOWELS[ch])
            i += 1
            continue

        if ch in _CONSONANTS:
            # Handle consonant + nukta
            if i + 1 < n and text[i + 1] == "़" and ch in _NUKTA_MAP:
                base = _NUKTA_MAP[ch]
                i += 2
            else:
                base = _CONSONANTS[ch]
                i += 1

            # Handle common conjuncts क्ष, त्र, ज्ञ
            if ch == "क" and i < n and text[i] == "्" and i + 1 < n and text[i + 1] == "ष":
                base = "ksh"
                i += 2
            elif ch == "त" and i < n and text[i] == "्" and i + 1 < n and text[i + 1] == "र":
                base = "tr"
                i += 2
            elif ch == "ज" and i < n and text[i] == "्" and i + 1 < n and text[i + 1] == "ञ":
                base = "gy"
                i += 2

            out.append(base)

            if i < n and text[i] == "्":
                i += 1
                continue

            if i < n and text[i] in _MATRAS:
                out.append(_MATRAS[text[i]])
                i += 1
                continue

            # Append inherent 'a' if next char is inside the same word (Hindi schwa deletion at word end).
            if i < n and (text[i] in _CONSONANTS or text[i] in _INDEPENDENT_VOWELS or text[i] in {"ं", "ँ", "ः"}):
                out.append("a")
            continue

        if ch in {"ं", "ँ"}:
            out.append("n")
            i += 1
            continue

        if ch == "ः":
            out.append("h")
            i += 1
            continue

        if ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
            continue

        if ch in {"्", "़"}:
            i += 1
            continue

        out.append(ch.lower())
        i += 1

    roman = "".join(out)
    # Normalize common phonetic variations in Hinglish
    roman = re.sub(r"w", "v", roman)
    roman = re.sub(r"aa+", "a", roman)
    roman = re.sub(r"ee+", "i", roman)
    roman = re.sub(r"oo+", "u", roman)
    return roman


def normalize_latin_query(text: str) -> str:
    """Normalize Latin/Hinglish query text for comparison with romanized Hindi."""
    t = text.lower()
    t = t.replace("w", "v")
    t = re.sub(r"aa+", "a", t)
    t = re.sub(r"ee+", "i", t)
    t = re.sub(r"oo+", "u", t)
    return t


def detect_language(query: str, override: str = "auto") -> LanguageCode:
    """Detect whether the user wrote in Hindi, Hinglish, or English."""
    if override in {"hi", "en", "hinglish"}:
        return override  # type: ignore[return-value]
    if _DEVANAGARI_RE.search(query):
        return "hi"
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(query)}
    if tokens & _HINGLISH_MARKERS:
        return "hinglish"
    return "en"


def _extract_keywords(query: str) -> list[str]:
    """Return meaningful query tokens plus bilingual expansions."""
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(query)]
    keywords: list[str] = []
    seen: set[str] = set()

    for tok in tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        if tok not in seen:
            keywords.append(tok)
            seen.add(tok)
        norm_tok = normalize_latin_query(tok)
        if norm_tok != tok and norm_tok not in seen:
            keywords.append(norm_tok)
            seen.add(norm_tok)
        for expansion in _CONCEPT_EXPANSIONS.get(tok, []):
            exp_low = expansion.lower()
            if exp_low not in seen:
                keywords.append(exp_low)
                seen.add(exp_low)

    return keywords


def extract_remote_search_term(query: str) -> str:
    """Extract clean core search keywords for Rsamachar API's ?search= query param."""
    tokens = [tok for tok in _TOKEN_RE.findall(query) if len(tok) >= 2 and tok.lower() not in _STOPWORDS]
    return " ".join(tokens) if tokens else query.strip()


def detect_intent(query: str, category_filter: str | None = None) -> tuple[str, str | None]:
    """Classify the user's intent and optional target category slug."""
    q_low = query.strip().lower()
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(q_low)]
    meaningful = [t for t in tokens if t not in _STOPWORDS]

    greeting_words = {"hi", "hello", "hey", "namaste", "namaskar", "नमस्ते", "नमस्कार", "हेलो", "हाय"}
    news_request_words = {
        "news", "latest", "today", "aaj", "khabar", "khabre", "khabren", "samachar",
        "headlines", "headline", "breaking", "live", "update", "updates",
        "खबर", "खबरें", "समाचार", "ताजा", "ताज़ा", "आज", "ब्रेकिंग", "लाइव",
    }
    if (
        tokens
        and len(tokens) <= 3
        and any(t in greeting_words for t in tokens)
        and not any(t in news_request_words for t in tokens)
        and all(t in greeting_words or t in _STOPWORDS for t in tokens)
    ):
        return "greeting", category_filter

    help_words = {"help", "features", "madad", "मदद"}
    if tokens and len(tokens) <= 4 and any(t in help_words for t in tokens):
        return "help", category_filter

    if category_filter:
        resolved_cat = _CATEGORY_ALIASES.get(category_filter.lower(), category_filter.lower())
        if not meaningful:
            return "category", resolved_cat

    # Check if user is purely asking for breaking news or live updates
    if any(w in tokens for w in {"breaking", "ब्रेकिंग"}) and len(meaningful) <= 2:
        return "breaking", category_filter

    if any(w in tokens for w in {"live", "लाइव"}) and len(meaningful) <= 2:
        return "live", category_filter

    # Check if query is a pure category browse request (e.g., "politics news", "मनोरंजन की खबरें")
    matched_cat = None
    for tok in tokens:
        if tok in _CATEGORY_ALIASES:
            matched_cat = _CATEGORY_ALIASES[tok]
            break
    if matched_cat and len(meaningful) <= 2:
        return "category", matched_cat

    # General latest headlines request
    latest_phrases = {
        "latest", "headlines", "headline", "top", "all", "today", "aaj", "taza", "taaza",
        "ताजा", "ताज़ा", "मुख्य", "सभी", "सारी",
    }
    if not meaningful or (len(meaningful) <= 2 and all(t in latest_phrases for t in meaningful)):
        return "latest", category_filter

    return "search", category_filter


def _char_wb_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> Counter[str]:
    """Generate scikit-learn style char_wb n-grams using pure Python."""
    counts: Counter[str] = Counter()
    for word in text.split():
        padded = f" {word} "
        length = len(padded)
        for n in range(min_n, max_n + 1):
            if length < n:
                continue
            for i in range(length - n + 1):
                counts[padded[i : i + n]] += 1
    return counts


def _partial_ratio(needle: str, haystack: str) -> float:
    """Pure-Python partial fuzzy similarity score in [0, 100]."""
    if not needle or not haystack:
        return 0.0
    if needle in haystack:
        return 100.0
    if len(haystack) <= len(needle):
        return SequenceMatcher(None, needle, haystack).ratio() * 100.0

    m = len(needle)
    best = 0.0
    matcher = SequenceMatcher(None, needle, haystack)
    for block in matcher.get_matching_blocks():
        if block.size == 0:
            continue
        start = max(0, block.b - block.a)
        window = haystack[start : start + m]
        score = SequenceMatcher(None, needle, window).ratio() * 100.0
        if score > best:
            best = score
            if best >= 99.5:
                return 100.0
    return best


@dataclass
class _IndexedArticle:
    article: Article
    search_blob: str
    roman_title: str
    roman_blob: str
    tfidf_vec: dict[str, float]


class ArticleSearchEngine:
    """Pure-Python hybrid TF-IDF + Fuzzy + Cross-Script search engine over Rsamachar articles."""

    def __init__(self) -> None:
        self._signature: tuple[tuple[int, str], ...] = ()
        self._indexed: list[_IndexedArticle] = []
        self._idf: dict[str, float] = {}

    def _ensure_index(self, articles: list[Article]) -> None:
        sig = tuple((a.id, a.title) for a in articles)
        if sig == self._signature and self._indexed:
            return

        docs_meta: list[tuple[Article, str, str, str, Counter[str]]] = []
        df: Counter[str] = Counter()

        for art in articles:
            roman_title = normalize_latin_query(romanize_devanagari(art.title))
            roman_body = normalize_latin_query(romanize_devanagari(art.clean_text))
            roman_cat = normalize_latin_query(romanize_devanagari(art.category.name))
            search_blob = (
                f"{art.title} {art.title} {art.category.name} {art.category.slug} "
                f"{art.full_url} {art.clean_text} {roman_title} {roman_title} {roman_cat} {roman_body}"
            ).lower()
            tf = _char_wb_ngrams(search_blob)
            for gram in tf:
                df[gram] += 1
            docs_meta.append((art, search_blob, roman_title, f"{roman_title} {roman_cat} {roman_body}", tf))

        n_docs = len(docs_meta)
        self._idf = {gram: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0 for gram, count in df.items()}

        self._indexed = []
        for art, search_blob, roman_title, roman_blob, tf in docs_meta:
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for gram, freq in tf.items():
                w = float(freq) * self._idf.get(gram, 1.0)
                vec[gram] = w
                norm_sq += w * w
            norm = math.sqrt(norm_sq) or 1.0
            for gram in vec:
                vec[gram] /= norm

            self._indexed.append(
                _IndexedArticle(
                    article=art,
                    search_blob=search_blob,
                    roman_title=roman_title,
                    roman_blob=roman_blob,
                    tfidf_vec=vec,
                )
            )

        self._signature = sig

    def _query_tfidf(self, query_text: str) -> dict[str, float]:
        tf = _char_wb_ngrams(query_text)
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for gram, freq in tf.items():
            idf = self._idf.get(gram)
            if idf is None:
                continue
            w = float(freq) * idf
            vec[gram] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) or 1.0
        for gram in vec:
            vec[gram] /= norm
        return vec

    @staticmethod
    def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        return sum(val * vec_b.get(k, 0.0) for k, val in vec_a.items())

    def search(
        self,
        articles: list[Article],
        query: str,
        category_slug: str | None = None,
        only_breaking: bool = False,
        only_live: bool = False,
        top_k: int = 4,
    ) -> list[tuple[Article, float]]:
        """Rank articles by relevance to the query and filters."""
        if not articles:
            return []

        self._ensure_index(articles)

        filtered_indices = [
            idx
            for idx, item in enumerate(self._indexed)
            if (not category_slug or item.article.category.slug.lower() == category_slug.lower())
            and (not only_breaking or item.article.is_breaking)
            and (not only_live or item.article.is_live_blog)
        ]
        if not filtered_indices:
            return []

        keywords = _extract_keywords(query)
        raw_tokens = [t.lower() for t in _TOKEN_RE.findall(query) if len(t) >= 2 and t.lower() not in _STOPWORDS]
        expanded_query = f"{query.lower()} {normalize_latin_query(query)} {' '.join(keywords)}".strip()

        # Build concept groups (one per meaningful query token) to enforce multi-concept coverage.
        concept_groups: list[list[str]] = []
        for tok in raw_tokens:
            group = [tok]
            norm_tok = normalize_latin_query(tok)
            if norm_tok != tok:
                group.append(norm_tok)
            for exp in _CONCEPT_EXPANSIONS.get(tok, []):
                exp_low = exp.lower()
                if exp_low not in group:
                    group.append(exp_low)
            concept_groups.append(group)

        q_vec = self._query_tfidf(expanded_query) if expanded_query else {}

        scored: list[tuple[Article, float]] = []
        for idx in filtered_indices:
            item = self._indexed[idx]
            art = item.article
            title_low = art.title.lower()
            body_low = art.clean_text.lower()

            score = self._cosine(q_vec, item.tfidf_vec) * 3.0

            # Exact and expanded keyword matches
            matched_keywords = 0
            for kw in keywords:
                if kw in title_low or kw in item.roman_title:
                    score += 1.6
                    matched_keywords += 1
                elif kw in body_low or kw in item.roman_blob:
                    score += 0.7
                    matched_keywords += 1

            # Count how many distinct query concept groups matched this article
            matched_concepts = 0
            title_concept_hits = 0
            for idx_grp, group in enumerate(concept_groups):
                tok = raw_tokens[idx_grp]
                norm_tok = normalize_latin_query(tok)
                in_title = any(term in title_low or term in item.roman_title for term in group)
                in_body = in_title or any(term in body_low or term in item.roman_blob for term in group)
                if not in_body and len(norm_tok) >= 4:
                    if (
                        _partial_ratio(norm_tok, item.roman_title) >= 86
                        or _partial_ratio(tok, title_low) >= 86
                        or _partial_ratio(norm_tok, item.roman_blob[:1200]) >= 88
                    ):
                        in_body = True
                if in_title:
                    title_concept_hits += 1
                if in_body:
                    matched_concepts += 1

            # Fuzzy match for Hinglish / typo resilience on raw tokens
            for tok in raw_tokens:
                norm_tok = normalize_latin_query(tok)
                if len(norm_tok) >= 4:
                    best_title_fuzz = max(
                        _partial_ratio(norm_tok, item.roman_title),
                        _partial_ratio(tok, title_low),
                    )
                    if best_title_fuzz >= 84:
                        score += 1.1 * (best_title_fuzz / 100.0)
                    else:
                        best_body_fuzz = _partial_ratio(norm_tok, item.roman_blob[:1200])
                        if best_body_fuzz >= 88:
                            score += 0.45 * (best_body_fuzz / 100.0)

            if art.is_breaking:
                score += 0.08
            if art.is_live_blog:
                score += 0.06

            # Reject weak false positives (e.g. "gold prize" matching Bigg Boss "prize money" with 0 "gold" hits)
            if concept_groups:
                if len(concept_groups) == 1:
                    if matched_concepts < 1 or score < 0.75:
                        continue
                else:
                    if matched_concepts < 2 and not (title_concept_hits >= 1 and score >= 1.8):
                        continue

            if not raw_tokens or score >= 0.35 or matched_keywords > 0:
                scored.append((art, round(score, 3)))

        scored.sort(key=lambda pair: (pair[1], pair[0].id), reverse=True)
        return scored[:top_k]

    @staticmethod
    def best_paragraphs(article: Article, query: str, max_paragraphs: int = 2) -> list[str]:
        """Select the most relevant paragraphs from an article for extractive answers."""
        if not article.paragraphs:
            return [article.summary] if article.summary else []

        keywords = _extract_keywords(query)
        roman_paras = [normalize_latin_query(romanize_devanagari(p)) for p in article.paragraphs]

        ranked: list[tuple[int, float, str]] = []
        for idx, para in enumerate(article.paragraphs):
            para_low = para.lower()
            r_para = roman_paras[idx]
            p_score = 0.0
            for kw in keywords:
                if kw in para_low or kw in r_para:
                    p_score += 1.0
            if idx == 0:
                p_score += 0.25
            ranked.append((idx, p_score, para))

        ranked.sort(key=lambda item: (item[1], -item[0]), reverse=True)
        chosen = sorted(ranked[:max_paragraphs], key=lambda item: item[0])
        return [item[2] for item in chosen]

    @staticmethod
    def to_card(article: Article, score: float = 0.0) -> ArticleCard:
        """Convert an Article into an ArticleCard response object."""
        return ArticleCard(
            id=article.id,
            title=article.title,
            summary=article.summary,
            category_name=article.category.name,
            category_slug=article.category.slug,
            is_breaking=article.is_breaking,
            is_live_blog=article.is_live_blog,
            live_status=article.live_status,
            thumbnail_url=article.thumbnail_url,
            image_url=article.image_url,
            full_url=article.full_url,
            score=score,
        )

    def build_extractive_reply(
        self,
        query: str,
        intent: str,
        language: LanguageCode,
        articles: list[Article],
        matched: list[tuple[Article, float]],
        category_slug: str | None = None,
    ) -> tuple[str, list[str]]:
        """Compose a helpful response in Hindi, English, or Hinglish without needing an LLM."""
        if intent == "greeting":
            if language == "hi":
                return (
                    "नमस्ते! मैं आरसमाचार (Rsamachar) न्यूज़ असिस्टेंट हूँ। आप मुझसे ताज़ा खबरें, ब्रेकिंग न्यूज़, "
                    "लाइव अपडेट या किसी भी विषय (रेलवे, शेयर बाजार, राजनीति, मनोरंजन, क्राइम-कानून) के बारे में हिंदी, English या Hinglish में पूछ सकते हैं।",
                    ["ताज़ा खबरें दिखाओ", "ब्रेकिंग न्यूज़ क्या है?", "शेयर बाजार का हाल बताओ", "बिग बॉस 20 कौन जीता?"],
                )
            if language == "hinglish":
                return (
                    "Namaste! Main Rsamachar News Assistant hoon. Aap mujhse aaj ki taaza khabrein, breaking news, "
                    "live updates ya kisi bhi topic ke baare mein Hindi, English ya Hinglish mein pooch sakte hain.",
                    ["Aaj ki breaking news kya hai?", "Bihar mein nayi train kaun si aayi?", "Bigg Boss 20 kaun jeeta?", "Sensex Nifty ka kya haal hai?"],
                )
            return (
                "Hello! I am the Rsamachar News Assistant. Ask me about today's headlines, breaking news, "
                "live updates, or any topic in Hindi, English, or Hinglish.",
                ["Show breaking news", "What's happening in Parliament?", "Who won Bigg Boss 20?", "Stock market update today"],
            )

        if intent == "help":
            if language == "hi":
                return (
                    "आप मुझसे ताज़ा समाचार खोजने, श्रेणी के अनुसार खबरें देखने (राष्ट्रीय, सियासत, मनोरंजन, बिजनेस, क्राइम-कानून), "
                    "ब्रेकिंग न्यूज़ और लाइव ब्लॉग की जानकारी लेने के लिए पूछ सकते हैं।",
                    ["राष्ट्रीय खबरें", "सियासत की ताज़ा खबर", "बिजनेस न्यूज़", "मनोरंजन अपडेट"],
                )
            if language == "hinglish":
                return (
                    "Aap mujhse breaking news, live updates, category-wise news (national, politics, business, entertainment, crime-kanun) "
                    "ya kisi bhi news article ke baare mein sawaal pooch sakte hain.",
                    ["Breaking news dikhao", "Live news update", "Business ki khabar", "Crime aur kanoon ki news"],
                )
            return (
                "You can ask me for breaking news, live blog updates, category news (National, Politics, Business, Entertainment, Crime-Law), "
                "or ask specific questions about any Rsamachar article in Hindi, English, or Hinglish.",
                ["Breaking news", "Live updates", "National news", "Business news"],
            )

        if not matched:
            if language == "hi":
                return (
                    "माफ़ कीजिए, इस विषय से जुड़ी कोई खबर अभी उपलब्ध फ़ीड में नहीं मिली। आप ताज़ा खबरें या दूसरी श्रेणी देख सकते हैं।",
                    ["ताज़ा खबरें दिखाओ", "ब्रेकिंग न्यूज़", "राष्ट्रीय खबरें", "सियासत की खबरें"],
                )
            if language == "hinglish":
                return (
                    "Maaf kijiye, is topic se judi koi khabar abhi available feed mein nahi mili. Aap taaza khabrein ya kisi category ke baare mein pooch sakte hain.",
                    ["Taaza khabrein dikhao", "Breaking news kya hai?", "Entertainment news", "Politics update"],
                )
            return (
                "Sorry, I couldn't find a matching news article in the current Rsamachar feed. Try asking for breaking news or latest headlines.",
                ["Show latest headlines", "Show breaking news", "National news", "Entertainment news"],
            )

        if intent in {"breaking", "live", "category", "latest"}:
            lines: list[str] = []
            if intent == "breaking":
                header = {
                    "hi": "ताज़ा ब्रेकिंग न्यूज़:",
                    "hinglish": "Aaj ki Breaking News:",
                    "en": "Latest Breaking News on Rsamachar:",
                }[language]
            elif intent == "live":
                header = {
                    "hi": "लाइव न्यूज़ अपडेट:",
                    "hinglish": "Live News Updates:",
                    "en": "Live News Updates:",
                }[language]
            elif intent == "category" and category_slug:
                cat_name = matched[0][0].category.name
                header = {
                    "hi": f"{cat_name} से जुड़ी प्रमुख खबरें:",
                    "hinglish": f"{cat_name} category ki pramukh khabrein:",
                    "en": f"Top stories in {cat_name} ({category_slug}):",
                }[language]
            else:
                header = {
                    "hi": "ताज़ा प्रमुख खबरें:",
                    "hinglish": "Aaj ki pramukh khabrein:",
                    "en": "Latest headlines from Rsamachar:",
                }[language]

            lines.append(header)
            for idx, (art, _) in enumerate(matched, start=1):
                badge = " [BREAKING]" if art.is_breaking else (" [LIVE]" if art.is_live_blog else "")
                lines.append(f"{idx}. {art.title}{badge}\n   {art.summary}")
            suggestions = _build_followup_suggestions(articles, language)
            return "\n\n".join(lines), suggestions

        # Specific search / Q&A
        top_art, _ = matched[0]
        key_paras = self.best_paragraphs(top_art, query, max_paragraphs=2)
        answer_body = "\n\n".join(key_paras)
        if language == "hi":
            reply = f"📰 **{top_art.title}**\n\n{answer_body}"
        elif language == "hinglish":
            reply = f"📰 **{top_art.title}** ({top_art.category.name})\n\n{answer_body}"
        else:
            reply = f"📰 **{top_art.title}** ({top_art.category.name})\n\n{answer_body}"

        if len(matched) > 1:
            related_header = {
                "hi": "संबंधित खबरें:",
                "hinglish": "Isse judi aur khabrein:",
                "en": "Related articles:",
            }[language]
            related_titles = "\n".join(f"• {art.title}" for art, _ in matched[1:3])
            reply = f"{reply}\n\n{related_header}\n{related_titles}"

        return reply, _build_followup_suggestions(articles, language)


def _build_followup_suggestions(articles: list[Article], language: LanguageCode) -> list[str]:
    """Generate concise follow-up suggestion chips from available articles."""
    if language == "hi":
        return ["ब्रेकिंग न्यूज़ दिखाओ", "लाइव अपडेट क्या है?", "शेयर बाजार की खबर", "मनोरंजन की खबरें"]
    if language == "hinglish":
        return ["Breaking news dikhao", "Live update kya hai?", "Bihar train news batao", "Bigg Boss 20 winner kaun hai?"]
    return ["Show breaking news", "Live updates", "PM Modi trade deal details", "Calcutta High Court verdict"]
