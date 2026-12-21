"""Optional OpenAI / Gemini RAG synthesis grounded in retrieved Rsamachar articles."""

from __future__ import annotations

import asyncio
import logging

from app.config import Settings, get_settings
from app.models import Article, ChatTurn
from app.search_engine import LanguageCode

logger = logging.getLogger(__name__)


class LLMService:
    """Generates natural grounded answers via OpenAI or Google Gemini when configured."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def active_provider(self) -> str | None:
        """Return the active configured LLM provider name or None."""
        pref = self.settings.llm_provider
        if pref == "none":
            return None
        if pref == "gemini":
            return "gemini" if self.settings.gemini_api_key.strip() else None
        if pref == "openai":
            return "openai" if self.settings.openai_api_key.strip() else None

        # auto: prefer Gemini if key exists, else OpenAI
        if self.settings.gemini_api_key.strip():
            return "gemini"
        if self.settings.openai_api_key.strip():
            return "openai"
        return None

    async def generate_answer(
        self,
        query: str,
        articles: list[Article],
        language: LanguageCode,
        history: list[ChatTurn] | None = None,
    ) -> tuple[str, str] | None:
        """Return (reply_text, provider_name) or None if unavailable/failed."""
        provider = self.active_provider()
        if not provider or not articles:
            return None

        system_prompt = self._build_system_prompt(language)
        context_block = self._format_articles_context(articles)
        user_prompt = (
            f"User Question: {query}\n\n"
            f"Rsamachar Articles Context:\n{context_block}\n\n"
            "Answer accurately using ONLY the context above. Include key facts, numbers, and names. "
            "Do not invent facts not present in the articles."
        )

        try:
            if provider == "gemini":
                text = await asyncio.to_thread(self._call_gemini, system_prompt, user_prompt, history or [])
                return (text, "gemini") if text else None
            if provider == "openai":
                text = await asyncio.to_thread(self._call_openai, system_prompt, user_prompt, history or [])
                return (text, "openai") if text else None
        except Exception as exc:
            logger.warning("LLM provider '%s' failed, falling back to hybrid search: %s", provider, exc)
            return None

        return None

    @staticmethod
    def _build_system_prompt(language: LanguageCode) -> str:
        lang_instruction = {
            "hi": "Reply in clear, natural Hindi (Devanagari script).",
            "en": "Reply in clear, concise English (translating facts accurately from the Hindi news articles).",
            "hinglish": "Reply in natural, friendly Hinglish (Hindi written in Roman/Latin script).",
        }[language]
        return (
            "You are the Rsamachar (आरसमाचार) AI News Assistant. "
            "You answer user questions strictly based on the provided Rsamachar news articles. "
            f"{lang_instruction} "
            "Keep answers concise, well-structured, and factual. If the context does not contain the answer, say so honestly."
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

    def _call_gemini(self, system_prompt: str, user_prompt: str, history: list[ChatTurn]) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key.strip())
        history_text = ""
        if history:
            recent = history[-6:]
            history_lines = [f"{t.role.upper()}: {t.content}" for t in recent]
            history_text = "Recent conversation:\n" + "\n".join(history_lines) + "\n\n"

        response = client.models.generate_content(
            model=self.settings.gemini_model,
            contents=f"{history_text}{user_prompt}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
            ),
        )
        return (response.text or "").strip()

    def _call_openai(self, system_prompt: str, user_prompt: str, history: list[ChatTurn]) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key.strip())
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history[-6:]:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": user_prompt})

        response = client.chat.completions.create(
            model=self.settings.openai_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0.2,
        )
        return (response.choices[0].message.content or "").strip()
