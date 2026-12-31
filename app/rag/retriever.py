"""pgvector retrieval layer supporting semantic, keyword, and hybrid (RRF) search.

Enforces tenant isolation and document-level access rules in SQL before any
candidate chunks leave the database.
"""

from dataclasses import dataclass
from typing import Any, Sequence

from sqlalchemy import Select, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Document, DocumentChunk
from app.rag.embeddings import get_embeddings_client


@dataclass(frozen=True)
class RetrievalResult:
    """Normalized chunk returned by RAG retrieval with citation metadata."""

    chunk_id: int
    document_id: int
    title: str
    source_type: str
    page_number: int | None
    content: str
    score: float
    retrieval_mode: str  # "vector" | "hybrid_rrf"
    metadata: dict[str, Any]


def _apply_access_and_metadata_filters(
    stmt: Select,
    *,
    tenant_id: str,
    user_id: str,
    metadata_filters: dict[str, Any] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    location: str | None = None,
    location_terms: Sequence[str] | None = None,
    match_location_in_content: bool = False,
) -> Select:
    """Apply tenant isolation, ACL visibility, date range, location, and JSONB metadata filters."""
    # Mandatory multi-tenant boundary
    stmt = stmt.where(DocumentChunk.tenant_id == tenant_id)

    # Document-level ACL: public/tenant docs are allowed; private docs require ownership
    stmt = stmt.where(
        (Document.access_level.in_(["public", "tenant"]))
        | ((Document.access_level == "private") & (Document.owner_user_id == user_id))
    )

    if metadata_filters:
        for key, value in metadata_filters.items():
            # Filter against parent Document metadata (e.g., category, language, source_table)
            stmt = stmt.where(Document.metadata_json[key].astext == str(value))

    if date_from:
        stmt = stmt.where(Document.metadata_json["published_date"].astext >= date_from)
    if date_to:
        stmt = stmt.where(Document.metadata_json["published_date"].astext <= date_to)

    if location:
        loc_clauses = [
            Document.metadata_json["state_slug"].astext == location,
            Document.metadata_json["city_slug"].astext == location,
        ]
        for term in (location_terms or (location,)):
            clean = str(term).strip()
            if not clean:
                continue
            pattern = f"%{clean}%"
            loc_clauses.append(Document.metadata_json["state_name"].astext.ilike(pattern))
            loc_clauses.append(Document.metadata_json["city_name"].astext.ilike(pattern))
            # Avoid short ASCII substrings like 'up'/'mp'/'ncr' falsely matching 'update'/'group'
            if (not clean.isascii()) or len(clean) >= 4:
                loc_clauses.append(Document.title.ilike(pattern))
                # Only scan body text as a fallback (avoids 'सूरत' matching 'खूबसूरत'/'इस सूरत में')
                if match_location_in_content:
                    loc_clauses.append(DocumentChunk.content.ilike(pattern))
        stmt = stmt.where(or_(*loc_clauses))

    return stmt


async def vector_search(
    *,
    session: AsyncSession,
    query: str,
    tenant_id: str,
    user_id: str,
    top_k: int = 5,
    max_distance: float = 0.65,
    metadata_filters: dict[str, Any] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    location: str | None = None,
    location_terms: Sequence[str] | None = None,
) -> list[RetrievalResult]:
    """Run cosine-distance similarity search using pgvector's HNSW index."""
    embeddings_client = get_embeddings_client()
    query_vector = await embeddings_client.aembed_query(query)

    # Cosine distance: 0 = identical, 2 = opposite (matches vector_cosine_ops)
    distance_expr = DocumentChunk.embedding.cosine_distance(query_vector).label("distance")

    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.page_number,
            DocumentChunk.content,
            DocumentChunk.metadata_json,
            Document.title,
            Document.source_type,
            Document.metadata_json.label("doc_metadata"),
            distance_expr,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.embedding.is_not(None))
        .where(distance_expr <= max_distance)
        .order_by(distance_expr)
        .limit(top_k)
    )
    stmt = _apply_access_and_metadata_filters(
        stmt,
        tenant_id=tenant_id,
        user_id=user_id,
        metadata_filters=metadata_filters,
        date_from=date_from,
        date_to=date_to,
        location=location,
        location_terms=location_terms,
    )

    rows = (await session.execute(stmt)).all()
    return [
        RetrievalResult(
            chunk_id=row.id,
            document_id=row.document_id,
            title=row.title,
            source_type=row.source_type,
            page_number=row.page_number,
            content=row.content,
            # Convert distance into a bounded similarity-like score for ranking/UI
            score=round(max(0.0, 1.0 - float(row.distance)), 4),
            retrieval_mode="vector",
            metadata={**(row.doc_metadata or {}), **(row.metadata_json or {})},
        )
        for row in rows
    ]


async def _keyword_search_ids(
    *,
    session: AsyncSession,
    query: str,
    tenant_id: str,
    user_id: str,
    limit: int = 20,
    metadata_filters: dict[str, Any] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    location: str | None = None,
    location_terms: Sequence[str] | None = None,
) -> list[int]:
    """Run Postgres full-text search and return ranked chunk IDs for RRF fusion."""
    ts_query = func.plainto_tsquery("english", query)
    ts_vector = func.to_tsvector("english", DocumentChunk.content)
    rank_expr = func.ts_rank_cd(ts_vector, ts_query).label("rank")

    stmt = (
        select(DocumentChunk.id)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(ts_vector.op("@@")(ts_query))
        .order_by(rank_expr.desc())
        .limit(limit)
    )
    stmt = _apply_access_and_metadata_filters(
        stmt,
        tenant_id=tenant_id,
        user_id=user_id,
        metadata_filters=metadata_filters,
        date_from=date_from,
        date_to=date_to,
        location=location,
        location_terms=location_terms,
    )

    rows = (await session.execute(stmt)).all()
    return [row.id for row in rows]


def _rrf_fuse(
    vector_results: Sequence[RetrievalResult],
    keyword_ids: Sequence[int],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievalResult]:
    """Merge vector and keyword rankings with Reciprocal Rank Fusion (RRF)."""
    scores: dict[int, float] = {}
    by_id: dict[int, RetrievalResult] = {}

    for rank, item in enumerate(vector_results, start=1):
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        by_id[item.chunk_id] = item

    for rank, chunk_id in enumerate(keyword_ids, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    # Keep candidates present in vector_results (already ACL-filtered); fallback if needed
    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    fused: list[RetrievalResult] = []
    for cid in ranked_ids:
        if cid not in by_id:
            continue
        orig = by_id[cid]
        fused.append(
            RetrievalResult(
                chunk_id=orig.chunk_id,
                document_id=orig.document_id,
                title=orig.title,
                source_type=orig.source_type,
                page_number=orig.page_number,
                content=orig.content,
                score=round(scores[cid], 6),
                retrieval_mode="hybrid_rrf",
                metadata=orig.metadata,
            )
        )
        if len(fused) >= top_k:
            break

    return fused


async def _metadata_date_fallback_search(
    *,
    session: AsyncSession,
    tenant_id: str,
    user_id: str,
    top_k: int = 5,
    metadata_filters: dict[str, Any] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    location: str | None = None,
    location_terms: Sequence[str] | None = None,
) -> list[RetrievalResult]:
    """Return latest chunks matching strict date/location metadata when semantic similarity misses."""
    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.page_number,
            DocumentChunk.content,
            DocumentChunk.metadata_json,
            Document.title,
            Document.source_type,
            Document.metadata_json.label("doc_metadata"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .order_by(
            Document.metadata_json["published_at"].astext.desc(),
            Document.id.desc(),
            DocumentChunk.chunk_index.asc(),
        )
        .limit(max(top_k * 3, 12))
    )
    stmt = _apply_access_and_metadata_filters(
        stmt,
        tenant_id=tenant_id,
        user_id=user_id,
        metadata_filters=metadata_filters,
        date_from=date_from,
        date_to=date_to,
        location=location,
        location_terms=location_terms,
    )

    rows = (await session.execute(stmt)).all()
    results: list[RetrievalResult] = []
    seen_docs: set[int] = set()
    for row in rows:
        if row.document_id in seen_docs:
            continue
        seen_docs.add(row.document_id)
        results.append(
            RetrievalResult(
                chunk_id=row.id,
                document_id=row.document_id,
                title=row.title,
                source_type=row.source_type,
                page_number=row.page_number,
                content=row.content,
                score=1.0,
                retrieval_mode="metadata_date",
                metadata={**(row.doc_metadata or {}), **(row.metadata_json or {})},
            )
        )
        if len(results) >= top_k:
            break
    return results


async def hybrid_search(
    *,
    session: AsyncSession,
    query: str,
    tenant_id: str,
    user_id: str,
    top_k: int = 5,
    candidate_k: int = 20,
    max_distance: float = 0.75,
    metadata_filters: dict[str, Any] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    location: str | None = None,
    location_terms: Sequence[str] | None = None,
) -> list[RetrievalResult]:
    """Combine dense pgvector search and Postgres full-text search via RRF."""
    vec_hits = await vector_search(
        session=session,
        query=query,
        tenant_id=tenant_id,
        user_id=user_id,
        top_k=candidate_k,
        max_distance=max_distance,
        metadata_filters=metadata_filters,
        date_from=date_from,
        date_to=date_to,
        location=location,
        location_terms=location_terms,
    )
    if not vec_hits and (date_from or date_to):
        return await _metadata_date_fallback_search(
            session=session,
            tenant_id=tenant_id,
            user_id=user_id,
            top_k=top_k,
            metadata_filters=metadata_filters,
            date_from=date_from,
            date_to=date_to,
            location=location,
            location_terms=location_terms,
        )
    kw_ids = await _keyword_search_ids(
        session=session,
        query=query,
        tenant_id=tenant_id,
        user_id=user_id,
        limit=candidate_k,
        metadata_filters=metadata_filters,
        date_from=date_from,
        date_to=date_to,
        location=location,
        location_terms=location_terms,
    )
    return _rrf_fuse(vec_hits, kw_ids, top_k=top_k)
