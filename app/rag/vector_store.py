"""High-level RAG retrieval service combining hybrid search, ACLs, and reranking."""

from collections.abc import Sequence
from typing import Any
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.reranker import NoOpReranker, Reranker
from app.rag.retriever import RetrievalResult, hybrid_search, vector_search


class PgVectorStoreService:
    """Coordinates pgvector queries and optional reranking for the agent."""

    def __init__(self, reranker: Reranker | None = None) -> None:
        # Dependency-injected reranker makes unit testing and model swaps trivial
        self._reranker: Reranker = reranker or NoOpReranker()

    async def retrieve(
        self,
        *,
        session: AsyncSession,
        query: str,
        tenant_id: str,
        user_id: str,
        top_k: int = 5,
        use_hybrid: bool = True,
        metadata_filters: dict[str, Any] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        location: str | None = None,
        location_terms: Sequence[str] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve authorized chunks and apply optional reranking."""
        if use_hybrid:
            candidates = await hybrid_search(
                session=session,
                query=query,
                tenant_id=tenant_id,
                user_id=user_id,
                top_k=max(top_k * 2, 10),
                metadata_filters=metadata_filters,
                date_from=date_from,
                date_to=date_to,
                location=location,
                location_terms=location_terms,
            )
        else:
            candidates = await vector_search(
                session=session,
                query=query,
                tenant_id=tenant_id,
                user_id=user_id,
                top_k=max(top_k * 2, 10),
                metadata_filters=metadata_filters,
                date_from=date_from,
                date_to=date_to,
                location=location,
                location_terms=location_terms,
            )

        return await self._reranker.rerank(query=query, results=candidates, top_k=top_k)
