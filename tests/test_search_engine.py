"""Tests for Hindi, English, and Hinglish search and intent detection."""

from pathlib import Path

from app.article_service import ArticleService
from app.search_engine import ArticleSearchEngine, detect_intent, detect_language, romanize_devanagari


def _load_articles():
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_articles.json"
    return ArticleService._load_sample_articles(sample_path)


def test_romanize_devanagari():
    assert "bihar" in romanize_devanagari("बिहार")
    assert "modi" in romanize_devanagari("मोदी")
    assert "sansad" in romanize_devanagari("संसद")


def test_language_detection():
    assert detect_language("बिहार में नई ट्रेन") == "hi"
    assert detect_language("Bihar mein nayi train kaun si aayi?") == "hinglish"
    assert detect_language("Who won Bigg Boss 20?") == "en"
    assert detect_language("hello", override="hi") == "hi"


def test_intent_detection():
    assert detect_intent("नमस्ते")[0] == "greeting"
    assert detect_intent("hello")[0] == "greeting"
    assert detect_intent("today news")[0] == "latest"
    assert detect_intent("latest news")[0] == "latest"
    assert detect_intent("aaj ki khabar")[0] == "latest"
    assert detect_intent("hello today news")[0] == "latest"
    assert detect_intent("breaking news dikhao")[0] == "breaking"
    assert detect_intent("live update")[0] == "live"
    assert detect_intent("politics news") == ("category", "politics")
    assert detect_intent("khel") == ("category", "sports")
    assert detect_intent("खेल") == ("category", "sports")
    assert detect_intent("sports news") == ("category", "sports")
    assert detect_intent("Bihar train news")[0] == "search"


def test_multilingual_search_accuracy():
    articles = _load_articles()
    engine = ArticleSearchEngine()

    # English query -> Bihar Amrit Bharat train article (6057)
    res_en = engine.search(articles, "new railway train for Bihar and Gujarat")
    assert res_en and res_en[0][0].id == 6057

    # Hinglish query -> Bigg Boss 20 winner article (6055)
    res_hinglish = engine.search(articles, "Bigg Boss 20 kaun jeeta prize money")
    assert res_hinglish and res_hinglish[0][0].id == 6055

    # Hindi query -> Stock market article (6053)
    res_hi = engine.search(articles, "सेंसेक्स और निफ्टी शेयर बाजार")
    assert res_hi and res_hi[0][0].id == 6053

    # English query -> Calcutta High Court divorce article (6050)
    res_court = engine.search(articles, "Calcutta High Court wife stay matrimonial home divorce")
    assert res_court and res_court[0][0].id == 6050

    # Hinglish query -> 92 crore cyber fraud BCCI article (6051)
    res_cyber = engine.search(articles, "Pune bank cyber fraud BCCI")
    assert res_cyber and res_cyber[0][0].id == 6051

    # Unrelated price/prize queries must NOT false-positive match Bigg Boss prize money
    assert engine.search(articles, "Today gold prize") == []
    assert engine.search(articles, "Today gold price") == []
