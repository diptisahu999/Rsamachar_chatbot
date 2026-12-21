"""Tests for LLMService provider selection and Anthropic-compatible API calls."""

import asyncio
import json

import httpx

from app.config import Settings
from app.llm_service import LLMService
from app.models import Article, CategoryInfo


def test_active_provider_selection():
    assert LLMService(Settings(llm_provider="none", anthropic_auth_token="tok")).active_provider() is None
    assert (
        LLMService(
            Settings(
                llm_provider="auto",
                anthropic_auth_token="sk-test",
                anthropic_base_url="https://api-router.opustokens.workers.dev",
            )
        ).active_provider()
        == "anthropic"
    )
    assert LLMService(Settings(llm_provider="anthropic", anthropic_auth_token="sk-test")).active_provider() == "anthropic"


def test_call_anthropic_uses_custom_base_url_and_token():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and str(request.url).endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "claude-sonnet-4-20250514"}]})
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["x_api_key"] = request.headers.get("x-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": "बिहार के लिए दो नई अमृत भारत ट्रेनें मंजूर हुई हैं।"}]},
        )

    settings = Settings(
        llm_provider="anthropic",
        anthropic_base_url="https://api-router.opustokens.workers.dev",
        anthropic_auth_token="sk-test-token",
        anthropic_model="claude-sonnet-4-20250514",
    )
    svc = LLMService(settings)
    transport = httpx.MockTransport(handler)
    reply = asyncio.run(svc._call_anthropic("sys", "user q", [], transport=transport))

    assert captured["url"] == "https://api-router.opustokens.workers.dev/v1/messages"
    assert captured["auth"] == "Bearer sk-test-token"
    assert captured["x_api_key"] is None
    assert captured["body"]["model"] == "claude-sonnet-4-20250514"
    assert "अमृत भारत" in reply


def test_generate_answer_general_fallback_when_no_articles():
    class FakeLLM(LLMService):
        async def _call_anthropic(self, system_prompt, user_prompt, history, transport=None):
            assert "today gold price" in user_prompt
            return "Gold prices vary daily by city; check MCX or local jewellers."

    svc = FakeLLM(Settings(llm_provider="anthropic", anthropic_auth_token="sk-test-token"))
    result = asyncio.run(svc.generate_answer("today gold price", [], "en"))
    assert result is not None
    reply, provider = result
    assert provider == "anthropic"
    assert "Gold prices" in reply


def test_stream_anthropic_parses_sse_deltas():
    sse_bytes = (
        b'event: message_start\ndata: {"type":"message_start"}\n\n'
        b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello "}}\n\n'
        b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Rsamachar!"}}\n\n'
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and str(request.url).endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "claude-3-7-sonnet-20250219"}]})
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        assert body["model"] == "claude-3-7-sonnet-20250219"
        return httpx.Response(200, content=sse_bytes, headers={"content-type": "text/event-stream"})

    svc = LLMService(
        Settings(
            llm_provider="anthropic",
            anthropic_base_url="https://api-router.opustokens.workers.dev",
            anthropic_auth_token="sk-test-token",
            anthropic_model="auto",
        )
    )

    async def collect():
        return [c async for c in svc._stream_anthropic("sys", "q", [], transport=httpx.MockTransport(handler))]

    chunks = asyncio.run(collect())
    assert chunks == ["Hello ", "Rsamachar!"]


def test_call_anthropic_retries_discovered_model_on_503_model_not_found():
    tried_models = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and str(request.url).endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "claude-opus-4-5"}, {"id": "claude-sonnet-4-5"}]})
        body = json.loads(request.content.decode("utf-8"))
        tried_models.append(body["model"])
        if body["model"] == "claude-sonnet-4-20250514":
            return httpx.Response(
                503,
                json={"error": {"code": "model_not_found", "message": "Model is not available right now"}},
            )
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Working with discovered model"}]})

    svc = LLMService(
        Settings(
            llm_provider="anthropic",
            anthropic_base_url="https://api-router.opustokens.workers.dev",
            anthropic_auth_token="sk-test-token",
            anthropic_model="claude-sonnet-4-20250514",
        )
    )
    reply = asyncio.run(svc._call_anthropic("sys", "q", [], transport=httpx.MockTransport(handler)))
    assert reply == "Working with discovered model"
    assert tried_models == ["claude-sonnet-4-20250514", "claude-sonnet-4-5"]


def test_format_articles_context():
    art = Article(
        id=1,
        title="Test Title",
        clean_text="Clean body text.",
        summary="Summary text",
        full_url="https://rsamachar.com/test",
        category=CategoryInfo(name="राष्ट्रीय", slug="national"),
        is_breaking=True,
    )
    ctx = LLMService._format_articles_context([art])
    assert "Test Title [BREAKING]" in ctx
    assert "Clean body text." in ctx
