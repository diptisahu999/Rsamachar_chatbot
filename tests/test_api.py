"""FastAPI endpoint integration tests using offline sample fallback."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.article_service import ArticleService
from app.config import Settings
from app.llm_service import LLMService
from app.main import create_app


def _make_test_client() -> TestClient:
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_articles.json"
    settings = Settings(
        rsamachar_api_url="http://127.0.0.1:9/unreachable",
        sample_articles_path=sample_path,
        llm_provider="none",
        request_timeout_seconds=0.2,
    )
    app = create_app(
        settings=settings,
        article_service=ArticleService(settings),
        llm_service=LLMService(settings),
    )
    return TestClient(app)


def test_health_and_categories_and_articles():
    with _make_test_client() as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["article_count"] == 10
        assert h_data["feed_source"] == "sample_fallback"

        cats = client.get("/api/categories")
        assert cats.status_code == 200
        slugs = {c["slug"] for c in cats.json()}
        assert {"national", "entertainment", "politics", "business", "crime-kanun"} <= slugs

        breaking = client.get("/api/articles?breaking=true")
        assert breaking.status_code == 200
        assert len(breaking.json()) == 3


def test_chat_endpoint_multilingual():
    with _make_test_client() as client:
        # Greeting
        r1 = client.post("/api/chat", json={"message": "नमस्ते"})
        assert r1.status_code == 200
        assert r1.json()["intent"] == "greeting"
        assert r1.json()["detected_language"] == "hi"

        # Hinglish search
        r2 = client.post("/api/chat", json={"message": "Bihar mein kaun si nayi train aayi hai?"})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["detected_language"] == "hinglish"
        assert d2["articles"][0]["id"] == 6057

        # English breaking news
        r3 = client.post("/api/chat", json={"message": "Show breaking news"})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["intent"] == "breaking"
        assert all(card["is_breaking"] for card in d3["articles"])

        # Live blog query
        r4 = client.post("/api/chat", json={"message": "live update"})
        assert r4.status_code == 200
        d4 = r4.json()
        assert d4["intent"] == "live"
        assert d4["articles"][0]["id"] == 6054


def test_web_ui_and_widget_served():
    with _make_test_client() as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "Rsamachar" in home.text

        widget = client.get("/static/widget.js")
        assert widget.status_code == 200
        assert "rsamachar-chat-widget-root" in widget.text
