"""Unit tests for Reciprocal Rank Fusion and reranker pass-through behavior."""

import pytest
from app.rag.reranker import NoOpReranker
from app.rag.retriever import RetrievalResult, _rrf_fuse


def _make_item(chunk_id: int, score: float) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id=10,
        title="RSamachar Bulletin",
        source_type="db_record",
        page_number=None,
        content=f"Chunk {chunk_id}",
        score=score,
        retrieval_mode="vector",
        metadata={},
    )


def test_rrf_boosts_chunk_present_in_both_lists():
    vec = [_make_item(1, 0.9), _make_item(2, 0.8)]
    kw = [2, 3]  # chunk 2 appears in both vector and keyword hits
    fused = _rrf_fuse(vec, kw, top_k=2)

    assert [item.chunk_id for item in fused] == [2, 1]
    assert fused[0].retrieval_mode == "hybrid_rrf"


@pytest.mark.asyncio
async def test_noop_reranker_truncates_to_top_k():
    items = [_make_item(i, 0.5) for i in range(5)]
    reranked = await NoOpReranker().rerank("query", items, top_k=2)
    assert len(reranked) == 2
