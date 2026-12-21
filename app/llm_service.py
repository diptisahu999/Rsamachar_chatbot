"""Optional Anthropic / OpenAI / Gemini RAG & general fallback synthesis (batch + streaming)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

import httpx

from app.config import Settings, get_settings
from app.models import Article, ChatTurn
from app.search_engine import LanguageCode

logger = logging.getLogger(__name__)


class LLMService:
    """Generates grounded news answers (or general fallback answers) via Anthropic, OpenAI, or Gemini."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.last_error: str | None = None
        self._resolved_anthropic_model: str | None = None

    def active_provider(self) -> str | None:
        """Return the active configured LLM provider name or None."""
        pref = self.settings.llm_provider
        if pref == "none":
            return None
        if pref == "anthropic":
            return "anthropic" if self.settings.effective_anthropic_token else None
        if pref == "gemini":
            return "gemini" if self.settings.gemini_api_key.strip() else None
        if pref == "openai":
            return "openai" if self.settings.openai_api_key.strip() else None

        # auto: prefer Anthropic if token exists, else Gemini, else OpenAI
        if self.settings.effective_anthropic_token:
            return "anthropic"
        if self.settings.gemini_api_key.strip():
            return "gemini"
        if self.settings.openai_api_key.strip():
            return "openai"
        return None

    def _build_prompts(
        self,
        query: str,
        articles: list[Article],
        language: LanguageCode,
    ) -> tuple[str, str]:
        if articles:
            is_web = any(a.id < 0 for a in articles)
            system_prompt = self._build_system_prompt(language, has_articles=True)
            context_block = self._format_articles_context(articles)
            label = "Live Web Search Context" if is_web else "Rsamachar Articles Context"
            user_prompt = (
                f"User Question: {query}\n\n"
                f"{label}:\n{context_block}\n\n"
                "Give a direct, concise, factual answer using ONLY the context above (including exact rates, dates, "
                "numbers, and source names when available). Do not mention internal feed searches or missing articles."
            )
            return system_prompt, user_prompt

        system_prompt = self._build_system_prompt(language, has_articles=False)
        user_prompt = (
            f"User Question: {query}\n\n"
            "Give a helpful, concise, direct answer. If the user asks for live real-time prices or scores not available "
            "without live market data, state that briefly without fabricating exact current numbers."
        )
        return system_prompt, user_prompt

    async def generate_answer(
        self,
        query: str,
        articles: list[Article],
        language: LanguageCode,
        history: list[ChatTurn] | None = None,
    ) -> tuple[str, str] | None:
        """Return (reply_text, provider_name) or None if unavailable/failed."""
        provider = self.active_provider()
        if not provider:
            return None

        system_prompt, user_prompt = self._build_prompts(query, articles, language)

        try:
            if provider == "anthropic":
                text = await self._call_anthropic(system_prompt, user_prompt, history or [])
            elif provider == "gemini":
                text = await asyncio.to_thread(self._call_gemini, system_prompt, user_prompt, history or [])
            elif provider == "openai":
                text = await asyncio.to_thread(self._call_openai, system_prompt, user_prompt, history or [])
            else:
                return None

            if text:
                self.last_error = None
                return (text, provider)
            return None
        except Exception as exc:
            self.last_error = f"{provider}: {exc}"
            logger.warning("LLM provider '%s' failed, falling back to hybrid search: %s", provider, exc)
            return None

    async def stream_answer(
        self,
        query: str,
        articles: list[Article],
        language: LanguageCode,
        history: list[ChatTurn] | None = None,
    ) -> AsyncIterator[str]:
        """Yield response text chunks from the active LLM provider.

        Raises RuntimeError if no provider is active or streaming fails before yielding.
        """
        provider = self.active_provider()
        if not provider:
            raise RuntimeError("No active LLM provider")

        system_prompt, user_prompt = self._build_prompts(query, articles, language)
        hist = history or []

        try:
            if provider == "anthropic":
                async for chunk in self._stream_anthropic(system_prompt, user_prompt, hist):
                    yield chunk
                self.last_error = None
                return

            if provider == "openai":
                async for chunk in self._stream_sync_iter(
                    lambda: self._iter_openai(system_prompt, user_prompt, hist)
                ):
                    yield chunk
                self.last_error = None
                return

            if provider == "gemini":
                async for chunk in self._stream_sync_iter(
                    lambda: self._iter_gemini(system_prompt, user_prompt, hist)
                ):
                    yield chunk
                self.last_error = None
                return
        except Exception as exc:
            self.last_error = f"{provider}: {exc}"
            logger.warning("LLM stream '%s' failed: %s", provider, exc)
            raise

    @staticmethod
    async def _stream_sync_iter(factory) -> AsyncIterator[str]:
        """Bridge a synchronous token iterator into an async generator via asyncio.Queue."""
        queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker() -> None:
            try:
                for chunk in factory():
                    if chunk:
                        loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        fut = asyncio.to_thread(worker)
        task = asyncio.create_task(fut)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            await task

    @staticmethod
    def _build_system_prompt(language: LanguageCode, has_articles: bool = True) -> str:
        lang_instruction = {
            "hi": "Reply in clear, natural Hindi (Devanagari script).",
            "en": "Reply in clear, concise English.",
            "hinglish": "Reply in natural, friendly Hinglish (Hindi written in Roman/Latin script).",
        }[language]
        if has_articles:
            return (
                "You are the Rsamachar (आरसमाचार) AI News Assistant. "
                "You answer user questions strictly based on the provided Rsamachar news articles. "
                f"{lang_instruction} "
                "Keep answers concise, well-structured, and factual."
            )
        return (
            "You are the Rsamachar (आरसमाचार) AI Assistant. "
            "No matching article was found in the Rsamachar news feed for the user's question, so provide a helpful general response. "
            f"{lang_instruction} "
            "Be concise, helpful, and honest if live real-time data is unavailable."
        )

    @staticmethod
    def _format_articles_context(articles: list[Article]) -> str:
        chunks: list[str] = []
        for idx, art in enumerate(articles[:4], start=1):
            flags: list[str] = []
            if art.is_breaking:
                flags.append("BREAKING")
            if art.is_live_blog:
                flags.append(f"LIVE ({art.live_status or 'live'})")
            flag_str = f" [{' | '.join(flags)}]" if flags else ""
            body = art.clean_text[:2200] if art.clean_text else art.summary
            chunks.append(
                f"[{idx}] Title: {art.title}{flag_str}\n"
                f"Category: {art.category.name} ({art.category.slug})\n"
                f"URL: {art.full_url}\n"
                f"Content: {body}"
            )
        return "\n\n---\n\n".join(chunks)

    def _build_anthropic_endpoint_and_headers(self) -> tuple[str, dict[str, str]]:
        base_url = self.settings.anthropic_base_url.strip().rstrip("/") or "https://api.anthropic.com"
        endpoint = base_url if base_url.endswith("/v1/messages") else f"{base_url}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "User-Agent": "RsamacharChatbot/1.0",
        }
        if self.settings.anthropic_auth_token.strip():
            headers["Authorization"] = f"Bearer {self.settings.anthropic_auth_token.strip()}"
        elif self.settings.anthropic_api_key.strip():
            headers["x-api-key"] = self.settings.anthropic_api_key.strip()
        return endpoint, headers

    def _build_anthropic_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[ChatTurn],
        model: str,
        stream: bool = False,
    ) -> dict:
        messages: list[dict[str, str]] = []
        for turn in history[-6:]:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": user_prompt})
        return {
            "model": model,
            "max_tokens": 700,
            "temperature": 0.2,
            "system": system_prompt,
            "messages": messages,
            "stream": stream,
        }

    @staticmethod
    def _rank_models(model_ids: list[str]) -> list[str]:
        """Order discovered models preferring sonnet -> haiku -> opus -> claude -> others."""
        def sort_key(mid: str) -> tuple[int, str]:
            low = mid.lower()
            if "sonnet" in low:
                tier = 0
            elif "haiku" in low:
                tier = 1
            elif "opus" in low:
                tier = 2
            elif "claude" in low:
                tier = 3
            else:
                tier = 4
            return (tier, low)

        seen: set[str] = set()
        unique = [m for m in model_ids if not (m in seen or seen.add(m))]
        return sorted(unique, key=sort_key)

    async def _discover_anthropic_models(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
    ) -> list[str]:
        """Query GET {ANTHROPIC_BASE_URL}/v1/models and return ranked candidate model IDs."""
        base_url = self.settings.anthropic_base_url.strip().rstrip("/") or "https://api.anthropic.com"
        if base_url.endswith("/v1/messages"):
            models_url = base_url[: -len("/messages")] + "/models"
        elif base_url.endswith("/v1"):
            models_url = f"{base_url}/models"
        else:
            models_url = f"{base_url}/v1/models"

        try:
            resp = await client.get(models_url, headers=headers)
            if resp.status_code >= 400:
                return []
            data = resp.json()
        except Exception:
            return []

        raw_list = data.get("data") if isinstance(data, dict) else data
        if not isinstance(raw_list, list) and isinstance(data, dict):
            raw_list = data.get("models")
        if not isinstance(raw_list, list):
            return []

        ids: list[str] = []
        for item in raw_list:
            if isinstance(item, str) and item.strip():
                ids.append(item.strip())
            elif isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]).strip())
        return self._rank_models(ids)

    async def _get_anthropic_candidates(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
    ) -> list[str]:
        """Return candidate model IDs to try for Anthropic requests."""
        configured = self.settings.anthropic_model.strip()
        if self._resolved_anthropic_model:
            return [self._resolved_anthropic_model]

        if configured and configured.lower() != "auto":
            discovered = await self._discover_anthropic_models(client, headers)
            return [configured] + [m for m in discovered if m != configured][:3]

        discovered = await self._discover_anthropic_models(client, headers)
        if discovered:
            return discovered[:4]
        return ["claude-sonnet-4-20250514", "claude-3-5-sonnet-20241022"]

    @staticmethod
    def _is_model_unavailable_error(status_code: int, body: str) -> bool:
        if status_code in {400, 404, 503}:
            low = body.lower()
            return "model_not_found" in low or "model" in low and ("not available" in low or "not found" in low)
        return False

    async def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[ChatTurn],
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> str:
        endpoint, headers = self._build_anthropic_endpoint_and_headers()

        async with httpx.AsyncClient(timeout=30.0, transport=transport) as client:
            candidates = await self._get_anthropic_candidates(client, headers)
            last_err: Exception | None = None

            for model_id in candidates:
                payload = self._build_anthropic_payload(system_prompt, user_prompt, history, model=model_id, stream=False)
                response = await client.post(endpoint, headers=headers, json=payload)
                if response.status_code >= 400:
                    err_text = response.text[:300]
                    last_err = RuntimeError(f"HTTP {response.status_code}: {err_text}")
                    if self._is_model_unavailable_error(response.status_code, err_text):
                        self._resolved_anthropic_model = None
                        continue
                    raise last_err

                self._resolved_anthropic_model = model_id
                data = response.json()
                parts = [
                    block.get("text", "")
                    for block in data.get("content", [])
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                return "\n".join(p for p in parts if p).strip()

            if last_err:
                raise last_err
            raise RuntimeError("No Anthropic models available")

    async def _stream_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[ChatTurn],
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> AsyncIterator[str]:
        endpoint, headers = self._build_anthropic_endpoint_and_headers()

        async with httpx.AsyncClient(timeout=60.0, transport=transport) as client:
            candidates = await self._get_anthropic_candidates(client, headers)
            last_err: Exception | None = None

            for model_id in candidates:
                payload = self._build_anthropic_payload(system_prompt, user_prompt, history, model=model_id, stream=True)
                async with client.stream("POST", endpoint, headers=headers, json=payload) as response:
                    if response.status_code >= 400:
                        body = (await response.aread()).decode("utf-8", errors="replace")[:300]
                        last_err = RuntimeError(f"HTTP {response.status_code}: {body}")
                        if self._is_model_unavailable_error(response.status_code, body):
                            self._resolved_anthropic_model = None
                            continue
                        raise last_err

                    self._resolved_anthropic_model = model_id
                    async for line in response.aiter_lines():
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
                            if delta.get("type") == "text_delta" and delta.get("text"):
                                yield str(delta["text"])
                        elif ev_type == "error":
                            err = event.get("error") or {}
                            raise RuntimeError(str(err.get("message") or err))
                    return

            if last_err:
                raise last_err

    def _call_gemini(self, system_prompt: str, user_prompt: str, history: list[ChatTurn]) -> str:
        return "".join(self._iter_gemini(system_prompt, user_prompt, history)).strip()

    def _iter_gemini(self, system_prompt: str, user_prompt: str, history: list[ChatTurn]):
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key.strip())
        history_text = ""
        if history:
            recent = history[-6:]
            history_lines = [f"{t.role.upper()}: {t.content}" for t in recent]
            history_text = "Recent conversation:\n" + "\n".join(history_lines) + "\n\n"

        for chunk in client.models.generate_content_stream(
            model=self.settings.gemini_model,
            contents=f"{history_text}{user_prompt}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
            ),
        ):
            if chunk.text:
                yield chunk.text

    def _call_openai(self, system_prompt: str, user_prompt: str, history: list[ChatTurn]) -> str:
        return "".join(self._iter_openai(system_prompt, user_prompt, history)).strip()

    def _iter_openai(self, system_prompt: str, user_prompt: str, history: list[ChatTurn]):
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key.strip())
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history[-6:]:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": user_prompt})

        stream = client.chat.completions.create(
            model=self.settings.openai_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0.2,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta
