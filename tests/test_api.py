"""FastAPI endpoint integration tests using offline sample fallback."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.article_service import ArticleService
from app.config import Settings
from app.llm_service import LLMService
from app.main import create_app
from app.web_search import WebSearchResult, WebSearchService


def _make_test_client() -> TestClient:
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_articles.json"
    settings = Settings(
        rsamachar_api_url="http://127.0.0.1:9/unreachable",
        sample_articles_path=sample_path,
        llm_provider="none",
        enable_web_search=False,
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


def test_chat_uses_llm_fallback_when_no_article_matches():
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_articles.json"
    settings = Settings(
        rsamachar_api_url="http://127.0.0.1:9/unreachable",
        sample_articles_path=sample_path,
        llm_provider="anthropic",
        anthropic_auth_token="sk-test",
        enable_web_search=False,
        request_timeout_seconds=0.2,
    )

    class StubLLM(LLMService):
        async def _call_anthropic(self, system_prompt, user_prompt, history, transport=None):
            return "Real-time gold prices are not in the Rsamachar feed; check live bullion rates."

    app = create_app(
        settings=settings,
        article_service=ArticleService(settings),
        llm_service=StubLLM(settings),
    )
    with TestClient(app) as client:
        res = client.post("/api/chat", json={"message": "today gold price"})
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == "anthropic"
        assert data["articles"] == []
        assert "gold prices" in data["reply"].lower()


def test_chat_uses_web_search_and_llm_when_no_article_matches():
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_articles.json"
    settings = Settings(
        rsamachar_api_url="http://127.0.0.1:9/unreachable",
        sample_articles_path=sample_path,
        llm_provider="anthropic",
        anthropic_auth_token="sk-test",
        enable_web_search=True,
        request_timeout_seconds=0.2,
    )

    class StubWebSearch(WebSearchService):
        async def search(self, query, language="en", max_results=None):
            return [
                WebSearchResult(
                    title="Gold Rate Today: 24K Rs 78,500 per 10g",
                    url="https://example.com/gold-today",
                    snippet="Today 24K gold rate in India is Rs 78,500 per 10g.",
                    source="Google News",
                )
            ]

    class StubLLM(LLMService):
        async def _call_anthropic(self, system_prompt, user_prompt, history, transport=None):
            assert "78,500" in user_prompt
            return "Today's 24K gold price in India is around ₹78,500 per 10g based on Google News."

    app = create_app(
        settings=settings,
        article_service=ArticleService(settings),
        llm_service=StubLLM(settings),
        web_search_service=StubWebSearch(settings),
    )
    with TestClient(app) as client:
        res = client.post("/api/chat", json={"message": "gold price"})
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == "anthropic+web"
        assert data["source"] == "web_search"
        assert len(data["articles"]) == 1
        assert "78,500" in data["reply"]


def test_chat_stream_endpoint_emits_sse_events():
    with _make_test_client() as client:
        with client.stream("POST", "/api/chat/stream", json={"message": "Bihar train news"}) as res:
            assert res.status_code == 200
            assert res.headers["content-type"].startswith("text/event-stream")
            raw = "".join(res.iter_text())
        assert "event: start" in raw
        assert "event: delta" in raw
        assert "event: done" in raw
        assert "6057" in raw


def test_chat_uses_rsamachar_remote_search_without_calling_llm():
    from app.article_service import normalize_article

    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_articles.json"
    settings = Settings(
        rsamachar_api_url="http://127.0.0.1:9/unreachable",
        sample_articles_path=sample_path,
        llm_provider="anthropic",
        anthropic_auth_token="sk-test",
        enable_web_search=False,
        request_timeout_seconds=0.2,
    )

    class StubArticleService(ArticleService):
        async def search_remote(self, search: str, limit: int = 10, offset: int = 0):
            assert search == "cricket"
            return [
                normalize_article(
                    {
                        "id": 6015,
                        "title": "जानसेन को NOC देने से इनकार की खबरों पर CSA की सफाई",
                        "is_breaking": "1",
                        "description": "<p>क्रिकेट साउथ अफ्रीका ने इस मामले पर बयान जारी किया है।</p>",
                        "full_url": "https://rsamachar.com/sports/news/csa-statement-jansen-noc",
                        "category": {"name": "खेल", "slug": "sports"},
                    }
                )
            ]

    class FailIfCalledLLM(LLMService):
        async def generate_answer(self, *args, **kwargs):
            raise AssertionError("LLM should NOT be called when Rsamachar API returns an article")

    app = create_app(
        settings=settings,
        article_service=StubArticleService(settings),
        llm_service=FailIfCalledLLM(settings),
    )
    with TestClient(app) as client:
        res = client.post("/api/chat", json={"message": "cricket news"})
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == "rsamachar-api"
        assert data["articles"][0]["id"] == 6015
        assert "जानसेन" in data["reply"]
