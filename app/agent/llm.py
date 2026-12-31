"""Optional chat LLM factory for tool-calling and grounded response generation."""

from collections.abc import AsyncIterator
import json
from typing import Any

import httpx

from app.core.config import Settings, get_settings


def _normalize_anthropic_base_url(raw: str) -> str:
    base_url = raw.rstrip("/") if raw else ""
    # Anthropic /v1/messages is appended automatically; avoid /v1/v1/messages
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    return base_url or "https://api.anthropic.com"


async def stream_anthropic_raw(
    *,
    system_prompt: str,
    messages: list[dict[str, str]],
    settings: Settings | None = None,
    max_tokens: int = 900,
    temperature: float = 0.2,
    timeout_seconds: float = 45.0,
) -> AsyncIterator[str]:
    """Stream text deltas directly from Anthropic-compatible `/v1/messages` SSE.

    Bypasses `langchain_anthropic`'s chunk parser, which can fail with
    `AttributeError: 'dict' object has no attribute 'model_dump'` on custom routers.
    """
    cfg = settings or get_settings()
    base_url = _normalize_anthropic_base_url(cfg.llm_base_url)
    endpoint = f"{base_url}/v1/messages"
    headers = {
        "x-api-key": cfg.llm_api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    payload = {
        "model": cfg.llm_model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system_prompt,
        "messages": messages,
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        async with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:250]
                raise RuntimeError(f"Anthropic stream HTTP {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                ev_type = event.get("type")
                if ev_type == "content_block_delta":
                    delta = event.get("delta") or {}
                    text = delta.get("text")
                    if delta.get("type") == "text_delta" and text:
                        yield str(text)
                elif ev_type == "error":
                    err = event.get("error") or {}
                    raise RuntimeError(str(err.get("message") or err))


def build_optional_llm(settings: Settings | None = None) -> Any | None:
    """Return a configured LangChain chat model when installed and keyed, else None."""
    cfg = settings or get_settings()
    if not cfg.llm_api_key:
        return None

    provider = cfg.llm_provider.lower().strip()
    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            return None
        return ChatGoogleGenerativeAI(
            model=cfg.llm_model,
            google_api_key=cfg.llm_api_key,
            temperature=0.2,
            max_output_tokens=900,
        )

    if provider in {"openai", "openai_compatible", "custom"}:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            return None
        return ChatOpenAI(
            model=cfg.llm_model,
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url or None,
            temperature=0.2,
            max_tokens=900,
        )

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            return None
        base_url = _normalize_anthropic_base_url(cfg.llm_base_url) if cfg.llm_base_url else ""
        # Use non-streaming JSON responses on LangChain's ChatAnthropic for custom routers;
        # `response_generator_node` streams tokens via `stream_anthropic_raw()` directly.
        is_custom_router = bool(base_url and "api.anthropic.com" not in base_url)
        return ChatAnthropic(
            model=cfg.llm_model,
            api_key=cfg.llm_api_key,
            base_url=base_url or None,
            temperature=0.2,
            max_tokens=900,
            disable_streaming=is_custom_router,
        )

    return None
