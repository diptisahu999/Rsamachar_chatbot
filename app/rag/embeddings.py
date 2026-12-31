"""Configurable embedding provider factory (local HuggingFace, HF Inference API, OpenAI, Gemini)."""

from __future__ import annotations
import os
import math
from functools import lru_cache
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings

from app.core.config import get_settings
from app.core.exceptions import AppError, ExternalServiceError


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def _extract_single_vector(raw: Any) -> list[float]:
    """Handle 1D vector or 2D token-matrix (mean-pooled) HF Inference responses."""
    if not isinstance(raw, list) or not raw:
        raise ExternalServiceError("HuggingFace embedding API returned an empty vector.")
    if isinstance(raw[0], (int, float)):
        return _l2_normalize([float(x) for x in raw])
    if isinstance(raw[0], list) and raw[0] and isinstance(raw[0][0], (int, float)):
        dim = len(raw[0])
        count = len(raw)
        pooled = [sum(float(tok[i]) for tok in raw) / count for i in range(dim)]
        return _l2_normalize(pooled)
    raise ExternalServiceError("Unexpected HuggingFace embedding API response shape.")


class HuggingFaceAPIEmbeddings(Embeddings):
    """Lightweight async/sync client for the Hugging Face Inference API (no local PyTorch needed)."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.api_key = api_key
        if base_url and base_url.strip():
            self.endpoint = base_url.strip().rstrip("/")
        else:
            self.endpoint = f"https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction"
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                self.endpoint,
                headers=self._headers(),
                json={"inputs": texts, "options": {"wait_for_model": True}},
            )
            if resp.status_code >= 400:
                raise ExternalServiceError(
                    f"HuggingFace embedding API returned HTTP {resp.status_code}: {resp.text[:250]}"
                )
            data = resp.json()
        if not isinstance(data, list) or len(data) != len(texts):
            raise ExternalServiceError("HuggingFace embedding API returned mismatched batch size.")
        return [_extract_single_vector(item) for item in data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                self.endpoint,
                headers=self._headers(),
                json={"inputs": texts, "options": {"wait_for_model": True}},
            )
            if resp.status_code >= 400:
                raise ExternalServiceError(
                    f"HuggingFace embedding API returned HTTP {resp.status_code}: {resp.text[:250]}"
                )
            data = resp.json()
        if not isinstance(data, list) or len(data) != len(texts):
            raise ExternalServiceError("HuggingFace embedding API returned mismatched batch size.")
        return [_extract_single_vector(item) for item in data]

    async def aembed_query(self, text: str) -> list[float]:
        return (await self.aembed_documents([text]))[0]


@lru_cache
def get_embeddings_client() -> Embeddings:
    """Return a cached LangChain Embeddings instance based on EMBEDDING_PROVIDER."""
    settings = get_settings()
    provider = settings.embedding_provider.lower().strip()
    emb_key = settings.embedding_api_key.strip() or None
    api_key = emb_key or settings.llm_api_key.strip() or None
    base_url = settings.embedding_base_url.strip() or None

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=api_key,
        )

    if provider in {"openai", "openai_compatible"}:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=api_key,
            base_url=base_url,
        )

    if provider == "huggingface_api" or (provider == "huggingface" and emb_key):
        if not emb_key:
            raise AppError(
                "EMBEDDING_API_KEY is required when EMBEDDING_PROVIDER=huggingface_api.",
                status_code=500,
                code="MISSING_EMBEDDING_API_KEY",
            )
        return HuggingFaceAPIEmbeddings(
            model=settings.embedding_model,
            api_key=emb_key,
            base_url=base_url,
        )

    if provider == "huggingface":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )

    raise AppError(
        f"Unsupported EMBEDDING_PROVIDER: '{provider}'",
        status_code=500,
        code="INVALID_EMBEDDING_PROVIDER",
    )
