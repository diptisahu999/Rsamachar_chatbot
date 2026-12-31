"""Optional post-retrieval reranking abstraction.

Keeps Phase 4 lightweight by default (pass-through) while allowing a
cross-encoder or API reranker to be plugged in without changing callers.
"""

from typing import Protocol, Sequence
from app.rag.retriever import RetrievalResult


class Reranker(Protocol):
    """Interface for reordering retrieved chunks by query-passage relevance."""

    async def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]: ...


class NoOpReranker:
    """Default reranker that preserves incoming hybrid/vector ranking."""

    async def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        return list(results[:top_k])
