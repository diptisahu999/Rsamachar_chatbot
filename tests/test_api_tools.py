"""Tests for allowlisted API execution, tenant enforcement, and write confirmation."""

from types import SimpleNamespace

import httpx
import pytest

from app.agent.executor import AgentExecutor
from app.agent.language import build_suggestions, detect_language
from app.agent.llm import build_optional_llm
from app.agent.media import (
    extract_videos_from_article,
    extract_videos_from_web_results,
    extract_youtube_id,
    format_relative_time,
)
from app.agent.memory import build_conversation_context
from app.agent.nodes import _extract_message_text, _split_answer_and_followups, api_executor_node, response_generator_node
from app.agent.prompts import _get_ist_period_and_greeting, build_generator_system_prompt, get_today_ist_label
from app.core.config import Settings
from app.core.exceptions import AppError, ExternalServiceError
from app.main import app
from app.services.api_client import (
    RSAMACHAR_SEARCH_API_NAME,
    ExternalApiClient,
    ExternalApiRegistry,
    ExternalApiSpec,
    build_default_api_client,
    build_default_api_registry,
)
from app.tools.api_tools import build_rsamachar_search_tool, normalize_rsamachar_articles


@pytest.mark.asyncio
async def test_api_client_calls_allowlisted_endpoint(monkeypatch):
    registry = ExternalApiRegistry()
    registry.register(
        ExternalApiSpec(
            name="rsamachar_bulletins",
            base_url="https://cms.example.invalid",
            path="/v1/bulletins",
            auth_token="Bearer secret-token",
        )
    )

    class DummyAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, method, url, headers=None, params=None, json=None):
            assert headers["Authorization"] == "Bearer secret-token"
            assert params == {"limit": 3}
            req = httpx.Request(method, url)
            return httpx.Response(200, json={"items": ["b1", "b2", "b3"]}, request=req)

    monkeypatch.setattr(httpx, "AsyncClient", DummyAsyncClient)
    client = ExternalApiClient(registry)
    result = await client.call("rsamachar_bulletins", tenant_id="rsamachar-prod", query_params={"limit": 3})

    assert result["status_code"] == 200
    assert result["data"]["items"] == ["b1", "b2", "b3"]


@pytest.mark.asyncio
async def test_api_client_blocks_unconfirmed_write():
    registry = ExternalApiRegistry()
    registry.register(
        ExternalApiSpec(
            name="publish_bulletin",
            base_url="https://cms.example.invalid",
            path="/v1/publish",
            method="POST",
            requires_confirmation=True,
        )
    )
    client = ExternalApiClient(registry)

    with pytest.raises(AppError) as exc:
        await client.call("publish_bulletin", tenant_id="rsamachar-prod", confirmed=False)
    assert exc.value.code == "CONFIRMATION_REQUIRED"


@pytest.mark.asyncio
async def test_api_client_rejects_path_traversal():
    registry = ExternalApiRegistry()
    registry.register(
        ExternalApiSpec(
            name="article_detail",
            base_url="https://cms.example.invalid",
            path="/v1/articles/{article_id}",
        )
    )
    client = ExternalApiClient(registry)

    with pytest.raises(ExternalServiceError):
        try:
            await client.call("article_detail", tenant_id="t1", path_params={"article_id": "../admin"})
        except ValueError as err:
            raise ExternalServiceError(str(err)) from err


@pytest.mark.asyncio
async def test_rsamachar_search_tool_sends_rtoken_and_query_params(monkeypatch):
    settings = Settings(
        rsamachar_api_base_url="http://192.168.1.235:8000",
        rsamachar_api_path="/api/v1/py-articles-list",
        rsamachar_api_token="test-rtoken-value",
    )
    registry = build_default_api_registry(settings)
    spec = registry.get(RSAMACHAR_SEARCH_API_NAME)
    assert spec.method == "GET"
    assert spec.path == "/api/v1/py-articles-list"
    assert spec.auth_header_name == "rtoken"
    assert "auth_token" not in registry.list_metadata()[0]

    captured = {}

    class DummyAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, method, url, headers=None, params=None, json=None):
            captured["method"] = method
            captured["url"] = url
            captured["headers"] = headers
            captured["params"] = params
            req = httpx.Request(method, url)
            return httpx.Response(200, json={"results": [{"title": "Gujarat Update"}]}, request=req)

    monkeypatch.setattr(httpx, "AsyncClient", DummyAsyncClient)
    client = build_default_api_client(settings)
    search_tool = build_rsamachar_search_tool(client, tenant_id="rsamachar-prod")

    assert "tenant_id" not in search_tool.args
    assert set(search_tool.args.keys()) == {"search", "limit", "offset"}

    result = await search_tool.ainvoke({"search": "gujarat", "limit": 10, "offset": 0})
    assert captured["method"] == "GET"
    assert captured["url"] == "http://192.168.1.235:8000/api/v1/py-articles-list"
    assert captured["headers"]["rtoken"] == "test-rtoken-value"
    assert captured["headers"]["X-Tenant-Id"] == "rsamachar-prod"
    assert captured["params"] == {"search": "gujarat", "limit": 10, "offset": 0}
    assert result["data"]["results"][0]["title"] == "Gujarat Update"

    await search_tool.ainvoke({"limit": 5, "offset": 10})
    assert captured["params"] == {"limit": 5, "offset": 10}


@pytest.mark.asyncio
async def test_api_executor_node_invokes_bound_tool_calls(monkeypatch):
    settings = Settings(
        rsamachar_api_base_url="http://192.168.1.235:8000",
        rsamachar_api_path="/api/v1/py-articles-list",
        rsamachar_api_token="test-rtoken-value",
    )

    class DummyAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, method, url, headers=None, params=None, json=None):
            assert headers["rtoken"] == "test-rtoken-value"
            req = httpx.Request(method, url)
            return httpx.Response(200, json={"items": ["story-1"]}, request=req)

    class FakeBoundLlm:
        async def ainvoke(self, query):
            assert query == "latest gujarat news"
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_rsamachar_news",
                        "args": {"search": "gujarat", "limit": 10, "offset": 0},
                    }
                ]
            )

    class FakeToolLlm:
        def __init__(self):
            self.bound_tool_names = []

        def bind_tools(self, tools):
            self.bound_tool_names = [t.name for t in tools]
            return FakeBoundLlm()

    monkeypatch.setattr(httpx, "AsyncClient", DummyAsyncClient)
    fake_llm = FakeToolLlm()
    client = build_default_api_client(settings)

    out = await api_executor_node(
        {
            "query": "latest gujarat news",
            "rewritten_query": "latest gujarat news",
            "tenant_id": "rsamachar-prod",
        },
        api_client=client,
        tool_llm=fake_llm,
    )
    assert fake_llm.bound_tool_names == ["search_rsamachar_news"]
    assert out["source_results"]["api"]["status"] == "ok"
    assert len(out["source_results"]["api"]["items"]) == 1
    assert out["tool_errors"] == []


@pytest.mark.asyncio
async def test_api_executor_node_reports_missing_token():
    settings = Settings(rsamachar_api_token="")
    client = build_default_api_client(settings)

    out = await api_executor_node(
        {"query": "latest gujarat news", "tenant_id": "rsamachar-prod"},
        api_client=client,
        tool_llm=object(),
    )
    assert out["source_results"]["api"]["status"] == "disabled"
    assert out["tool_errors"][0]["code"] == "API_NOT_CONFIGURED"


def test_normalize_rsamachar_articles_strips_html_and_extracts_category():
    payload = {
        "STATUS": 1,
        "FLAG": True,
        "MESSAGE": "Articles fetched successfully",
        "DATA": [
            {
                "id": 101,
                "title": "Gujarat Budget Highlights",
                "sub_title": None,
                "brief_description": None,
                "description": "<p>State announces <b>new highway</b> project.</p>",
                "category": {"id": 3, "name": "Gujarat"},
                "is_breaking": "1",
                "is_live_blog": False,
                "full_url": "https://rsamachar.example/article/101",
                "thumbnail_url": "https://cdn.example/thumb.jpg",
            }
        ],
    }
    articles = normalize_rsamachar_articles(payload)
    assert len(articles) == 1
    assert articles[0]["id"] == 101
    assert articles[0]["category"] == "Gujarat"
    assert articles[0]["is_breaking"] is True
    assert articles[0]["summary"] == "State announces new highway project."
    assert articles[0]["full_url"] == "https://rsamachar.example/article/101"
    assert articles[0]["category_name"] == "Gujarat"
    assert articles[0]["thumbnail_url"] == "https://cdn.example/thumb.jpg"
    assert articles[0]["source_type"] == "api"
    assert articles[0]["videos"] == []


@pytest.mark.asyncio
async def test_api_only_executor_works_without_llm_or_db(monkeypatch):
    settings = Settings(
        rsamachar_api_base_url="http://192.168.1.235:8000",
        rsamachar_api_path="/api/v1/py-articles-list",
        rsamachar_api_token="test-rtoken-value",
    )
    captured = {}

    class DummyAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, method, url, headers=None, params=None, json=None):
            captured["params"] = params
            req = httpx.Request(method, url)
            return httpx.Response(
                200,
                json={
                    "STATUS": 1,
                    "FLAG": True,
                    "MESSAGE": "Articles fetched successfully",
                    "DATA": [
                        {
                            "id": 202,
                            "title": "Ahmedabad Metro Expansion",
                            "brief_description": "Phase 2 update",
                            "category": {"name": "Gujarat"},
                            "is_breaking": "0",
                            "full_url": "https://rsamachar.example/article/202",
                        }
                    ],
                },
                request=req,
            )

    monkeypatch.setattr(httpx, "AsyncClient", DummyAsyncClient)
    executor = AgentExecutor(
        api_client=build_default_api_client(settings),
        tool_llm=None,
        api_only=True,
        max_fallbacks=0,
    )
    result = await executor.invoke(
        query="Show latest Gujarat news",
        user_id="u1",
        tenant_id="rsamachar-prod",
        request_id="req-api-only",
    )
    assert captured["params"]["search"] == "gujarat"
    assert result["category"] == "APPLICATION_DATA"
    assert result["executed_sources"] == ["api"]
    assert "Ahmedabad Metro Expansion" in result["final_response"]
    assert result["citations"][0]["locator"] == "https://rsamachar.example/article/202"


@pytest.mark.asyncio
async def test_tools_and_chat_routes_are_mounted():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/v1/tools")
    assert res.status_code == 200
    body = res.json()
    assert body["tools"][0]["name"] == "rsamachar_search"
    assert "auth_token" not in body["tools"][0]


def test_anthropic_base_url_strips_trailing_v1_and_extracts_blocks():
    settings = Settings(
        llm_provider="anthropic",
        llm_api_key="dummy-key",
        llm_model="claude-sonnet-5",
        llm_base_url="https://api-router.opustokens.workers.dev/v1/",
    )
    llm = build_optional_llm(settings)
    assert llm is not None
    assert str(llm.anthropic_api_url).rstrip("/") == "https://api-router.opustokens.workers.dev"

    assert _extract_message_text([{"type": "text", "text": "Hello "}, {"type": "tool_use", "id": "x"}, {"type": "text", "text": "world"}]) == "Hello world"
    assert _extract_message_text("plain text") == "plain text"


def test_language_detection_and_suggestions():
    assert detect_language("गुजरात की ताज़ा खबरें") == "hi"
    assert detect_language("Gujarat mein kya hua aaj?") == "hinglish"
    assert detect_language("Latest Gujarat politics updates") == "en"
    assert detect_language("Latest news", override="hi") == "hi"

    tips = build_suggestions("Latest news", "hinglish", [{"category_name": "सियासत"}])
    assert len(tips) >= 2
    assert any("सियासत" in t for t in tips)


def test_video_extraction_from_article_and_web_results():
    assert extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://www.youtube.com/embed/abc123XYZ") == "abc123XYZ"

    article = {
        "title": "Budget Speech Highlights",
        "description": '<p>Watch now:</p><iframe src="https://www.youtube.com/embed/dQw4w9WgXcQ"></iframe>',
        "video_url": "https://youtu.be/dQw4w9WgXcQ",
    }
    videos = extract_videos_from_article(article)
    assert len(videos) == 1  # deduplicated
    assert videos[0]["provider"] == "youtube"
    assert videos[0]["video_id"] == "dQw4w9WgXcQ"
    assert videos[0]["embed_url"] == "https://www.youtube.com/embed/dQw4w9WgXcQ"
    assert videos[0]["thumbnail_url"] == "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg"

    web_vids = extract_videos_from_web_results(
        [
            {"title": "Gujarat Clip", "url": "https://www.youtube.com/watch?v=abc123XYZ", "source": "YouTube"},
            {"title": "Plain Article", "url": "https://example.com/news/1", "source": "Web"},
        ]
    )
    assert len(web_vids) == 1
    assert web_vids[0]["video_id"] == "abc123XYZ"


@pytest.mark.asyncio
async def test_api_only_executor_returns_cards_videos_suggestions_and_language(monkeypatch):
    settings = Settings(
        rsamachar_api_base_url="http://192.168.1.235:8000",
        rsamachar_api_path="/api/v1/py-articles-list",
        rsamachar_api_token="test-rtoken-value",
    )

    class DummyAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, method, url, headers=None, params=None, json=None):
            req = httpx.Request(method, url)
            return httpx.Response(
                200,
                json={
                    "STATUS": 1,
                    "FLAG": True,
                    "MESSAGE": "Articles fetched successfully",
                    "DATA": [
                        {
                            "id": 303,
                            "title": "Gujarat Rail Update",
                            "description": '<p>New train announced. https://youtu.be/abc123XYZ</p>',
                            "category": {"name": "Gujarat", "slug": "gujarat"},
                            "is_breaking": "1",
                            "thumbnail_url": "https://cdn.example/rail.jpg",
                            "full_url": "https://rsamachar.example/article/303",
                        }
                    ],
                },
                request=req,
            )

    monkeypatch.setattr(httpx, "AsyncClient", DummyAsyncClient)
    executor = AgentExecutor(
        api_client=build_default_api_client(settings),
        tool_llm=None,
        api_only=True,
        max_fallbacks=0,
    )
    result = await executor.invoke(
        query="Gujarat mein nayi train ki khabar",
        user_id="u1",
        tenant_id="rsamachar-prod",
        request_id="req-cards",
    )
    assert result["detected_language"] == "hinglish"
    assert len(result["articles"]) == 1
    assert result["articles"][0]["thumbnail_url"] == "https://cdn.example/rail.jpg"
    assert result["articles"][0]["is_breaking"] is True
    assert len(result["videos"]) == 1
    assert result["videos"][0]["video_id"] == "abc123XYZ"
    assert result["suggestions"]
    assert result["mode"] == "rsamachar-api"


@pytest.mark.asyncio
async def test_articles_categories_and_refresh_routes(monkeypatch):
    class DummyAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, method, url, headers=None, params=None, json=None):
            req = httpx.Request(method, url)
            return httpx.Response(
                200,
                json={
                    "STATUS": 1,
                    "FLAG": True,
                    "DATA": [
                        {
                            "id": 1,
                            "title": "Top Story",
                            "category": {"name": "Gujarat", "slug": "gujarat"},
                            "is_breaking": "1",
                            "full_url": "https://rsamachar.example/1",
                        }
                    ],
                },
                request=req,
            )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr("app.services.api_client.httpx.AsyncClient", DummyAsyncClient)
    transport = httpx.ASGITransport(app=app)
    async with real_async_client(transport=transport, base_url="http://test") as client:
        art_res = await client.get("/api/v1/articles?breaking=true")
        cat_res = await client.get("/api/v1/categories")
        ref_res = await client.post("/api/v1/refresh")

    assert art_res.status_code == 200
    assert art_res.json()[0]["title"] == "Top Story"
    assert cat_res.status_code == 200
    assert cat_res.json()[0]["slug"] == "gujarat"
    assert ref_res.status_code == 200
    assert ref_res.json()["status"] == "ok"


def test_conversation_context_keeps_last_2_pairs_and_summarizes_older():
    history = [
        {"role": "user", "content": "Gujarat news"},
        {"role": "assistant", "content": "Covered BJP leadership update in **Gujarat** https://rsamachar.example/1"},
        {"role": "user", "content": "Cricket updates"},
        {"role": "assistant", "content": "India won the match yesterday."},
        {"role": "user", "content": "Economy news"},
        {"role": "assistant", "content": "Sensex rose 300 points."},
        {"role": "user", "content": "Sports today"},
        {"role": "assistant", "content": "Latest IPL schedule announced."},
    ]
    summary, recent = build_conversation_context(history, max_recent_pairs=2)

    assert len(recent) == 4
    assert [t["content"] for t in recent] == [
        "Economy news",
        "Sensex rose 300 points.",
        "Sports today",
        "Latest IPL schedule announced.",
    ]
    assert "Gujarat news" in summary
    assert "Cricket updates" in summary
    assert "https://rsamachar.example/1" not in summary


@pytest.mark.asyncio
async def test_response_generator_includes_older_summary_and_last_2_pairs():
    captured_messages = []

    class FakeGeneratorLlm:
        async def ainvoke(self, messages):
            captured_messages.extend(messages)
            return SimpleNamespace(content="Follow-up answer.")

    history = [
        {"role": "user", "content": "Old Gujarat topic"},
        {"role": "assistant", "content": "Old Gujarat reply"},
        {"role": "user", "content": "Turn A"},
        {"role": "assistant", "content": "Reply A"},
        {"role": "user", "content": "Turn B"},
        {"role": "assistant", "content": "Reply B"},
    ]
    await response_generator_node(
        {
            "query": "Tell me more",
            "category": "GENERAL",
            "history": history,
            "source_results": {},
            "executed_sources": [],
        },
        generator_llm=FakeGeneratorLlm(),
    )
    # System + 2 recent pairs (4 msgs) + current query = 6 messages
    assert len(captured_messages) == 6
    assert "Old Gujarat topic" in captured_messages[0].content
    assert [m.content for m in captured_messages[1:5]] == ["Turn A", "Reply A", "Turn B", "Reply B"]


@pytest.mark.asyncio
async def test_fast_api_skips_tool_llm_for_latest_queries_and_uses_llm_for_followups(monkeypatch):
    settings = Settings(
        rsamachar_api_base_url="http://192.168.1.235:8000",
        rsamachar_api_path="/api/v1/py-articles-list",
        rsamachar_api_token="test-rtoken-value",
    )
    llm_calls = []

    class DummyAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, method, url, headers=None, params=None, json=None):
            req = httpx.Request(method, url)
            return httpx.Response(
                200,
                json={"STATUS": 1, "FLAG": True, "DATA": [{"id": 1, "title": "Latest Story", "full_url": "https://rsamachar.example/1"}]},
                request=req,
            )

    class SpyToolLlm:
        def bind_tools(self, tools):
            llm_calls.append("bind")
            return self

        async def ainvoke(self, inp):
            llm_calls.append("invoke")
            return SimpleNamespace(tool_calls=[{"name": "search_rsamachar_news", "args": {"limit": 4, "offset": 0}}])

    monkeypatch.setattr("app.services.api_client.httpx.AsyncClient", DummyAsyncClient)
    client = build_default_api_client(settings)
    spy = SpyToolLlm()

    # Fast path skips LLM #1 completely for "todays news" and "ताज़ा खबरें दिखाओ"
    out1 = await api_executor_node({"query": "todays news", "tenant_id": "t1"}, api_client=client, tool_llm=spy, fast_api=True)
    out2 = await api_executor_node({"query": "ताज़ा खबरें दिखाओ", "tenant_id": "t1"}, api_client=client, tool_llm=spy, fast_api=True)
    assert llm_calls == []
    assert out1["source_results"]["api"]["status"] == "ok"
    assert out2["source_results"]["api"]["status"] == "ok"

    # Contextual follow-up uses tool_llm
    await api_executor_node(
        {
            "query": "Tell me more about the second one",
            "tenant_id": "t1",
            "history": [{"role": "user", "content": "todays news"}, {"role": "assistant", "content": "1. A 2. B"}],
        },
        api_client=client,
        tool_llm=spy,
        fast_api=True,
    )
    assert llm_calls == ["bind", "invoke"]


@pytest.mark.asyncio
async def test_translation_and_memory_followups_route_to_general_without_api():
    assert detect_language("Translate that into hindi") == "hi"
    assert detect_language("Translate that into English") == "en"

    class FakeGeneratorLlm:
        async def ainvoke(self, messages):
            return SimpleNamespace(content="यहाँ हिंदी अनुवाद है।")

    executor = AgentExecutor(
        api_client=None,
        generator_llm=FakeGeneratorLlm(),
        api_only=True,
        fast_api=True,
        max_fallbacks=0,
    )
    history = [
        {"role": "user", "content": "todays news"},
        {"role": "assistant", "content": "Former PM Sheikh Hasina appeared publicly."},
    ]
    res1 = await executor.invoke(
        query="Translate that into hindi",
        user_id="u1",
        tenant_id="t1",
        request_id="req-tr",
        history=history,
    )
    assert res1["category"] == "GENERAL"
    assert res1["detected_language"] == "hi"
    assert res1["executed_sources"] == []
    assert "हिंदी अनुवाद" in res1["final_response"]

    res2 = await executor.invoke(
        query="What was the very first topic I asked about?",
        user_id="u1",
        tenant_id="t1",
        request_id="req-recap",
        history=history,
    )
    assert res2["category"] == "GENERAL"
    assert res2["executed_sources"] == []


def test_dynamic_followups_relative_time_content_and_ist_prompt():
    # Split trailing FOLLOWUPS line
    answer, followups = _split_answer_and_followups(
        "Here are today's highlights.\n\nFOLLOWUPS: What happened in Kutch? | Why was parole cancelled? | Show markets"
    )
    assert answer == "Here are today's highlights."
    assert followups == ["What happened in Kutch?", "Why was parole cancelled?", "Show markets"]

    # IST date & time-of-day injected into prompt
    prompt = build_generator_system_prompt("Reply in Hinglish.")
    assert get_today_ist_label() in prompt
    assert "IST (" in prompt
    assert "FOLLOWUPS:" in prompt
    assert _get_ist_period_and_greeting(9) == ("morning", "Good morning")
    assert _get_ist_period_and_greeting(16) == ("afternoon", "Good afternoon")
    assert _get_ist_period_and_greeting(19) == ("evening", "Good evening")
    assert _get_ist_period_and_greeting(23) == ("night", "Good evening")

    # Relative time formatting
    import time
    now = time.time()
    assert format_relative_time(now - 30) == "Just now"
    assert format_relative_time(now - 3600 * 3 - 5) == "3 hours ago"
    assert format_relative_time(now - 86400 * 6 - 5) == "6 days ago"
    assert format_relative_time(None) is None

    # Richer `content` kept alongside compact `summary`, plus published_label on article & video
    payload = {
        "DATA": [
            {
                "id": 9,
                "title": "Long Article",
                "description": "<p>" + ("Important news detail. " * 25) + "</p><iframe src='https://www.youtube.com/embed/abc123XYZ'></iframe>",
                "published_at": now - 86400 * 2 - 5,
                "duration": "4:32",
                "full_url": "https://rsamachar.example/9",
            }
        ]
    }
    articles = normalize_rsamachar_articles(payload)
    assert len(articles[0]["summary"]) <= 280
    assert len(articles[0]["content"]) > len(articles[0]["summary"])
    assert articles[0]["published_label"] == "2 days ago"
    assert articles[0]["videos"][0]["published_label"] == "2 days ago"
    assert articles[0]["videos"][0]["duration"] == "4:32"


@pytest.mark.asyncio
async def test_api_client_circuit_breaker_fast_fails_after_outage(monkeypatch):
    from app.core.exceptions import ExternalServiceError

    calls = {"count": 0}

    class FailingAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, **_kwargs):
            calls["count"] += 1
            raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr("app.services.api_client.httpx.AsyncClient", FailingAsyncClient)

    registry = ExternalApiRegistry()
    registry.register(
        ExternalApiSpec(
            name="flaky_news",
            base_url="https://down.example",
            path="/api/v1/list",
            timeout_seconds=1.0,
            max_retries=1,
        )
    )
    client = ExternalApiClient(registry, cache_ttl_seconds=0.0, circuit_cooldown_seconds=60.0)

    # First call tries 1 + max_retries (2 attempts) and opens the circuit
    with pytest.raises(ExternalServiceError):
        await client.call("flaky_news", tenant_id="rsamachar-prod")
    assert calls["count"] == 2

    # Second call fast-fails immediately without touching HTTP
    with pytest.raises(ExternalServiceError, match="circuit open"):
        await client.call("flaky_news", tenant_id="rsamachar-prod")
    assert calls["count"] == 2
