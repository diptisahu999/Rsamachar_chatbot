"""Database-to-pgvector RAG synchronization pipeline.

Pulls structured records directly from a source database (e.g., RSamachar articles),
chunks them, generates embeddings, and upserts/prunes `DocumentChunk` rows without
manual file uploads.
"""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import hashlib
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.database.models import Document, DocumentChunk
from app.rag.chunking import chunk_documents
from app.rag.embeddings import get_embeddings_client


@dataclass(frozen=True)
class SourceRecord:
    """Normalized row pulled from an external or internal database table."""

    source_table: str          # e.g., "articles", "bulletins"
    source_record_id: str      # Primary key from the source DB as string
    title: str
    body: str
    tenant_id: str
    owner_user_id: str | None = None
    access_level: str = "tenant"  # private | tenant | public
    metadata: dict[str, Any] | None = None


# Fetcher callback: supply a read-only query against the RSamachar DB in Phase 4/worker setup.
SourceFetcher = Callable[[str | None, int], Awaitable[tuple[Sequence[SourceRecord], str | None]]]


def compute_content_hash(title: str, body: str) -> str:
    """Deterministic SHA-256 fingerprint used to skip unchanged DB records."""
    payload = f"{title}\n\n{body}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


async def sync_records_to_pgvector(
    *,
    session: AsyncSession,
    records: Sequence[SourceRecord],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> dict[str, int]:
    """Upsert changed DB records into `documents` and `document_chunks` with embeddings.

    Returns counts for observability/logging: inserted, updated, skipped, chunks_written.
    """
    settings = get_settings()
    embeddings_client = get_embeddings_client()
    expected_dim = settings.embedding_dimensions

    stats = {"inserted": 0, "updated": 0, "skipped": 0, "chunks_written": 0}

    for record in records:
        content_hash = compute_content_hash(record.title, record.body)
        source_key = f"{record.source_table}:{record.source_record_id}"

        # Look up existing synced document scoped to tenant + source identity
        stmt = select(Document).where(
            Document.tenant_id == record.tenant_id,
            Document.source_type == "db_record",
            Document.metadata_json["source_key"].astext == source_key,
        )
        existing = (await session.execute(stmt)).scalar_one_or_none()

        merged_meta = {
            **(record.metadata or {}),
            "source_key": source_key,
            "source_table": record.source_table,
            "source_record_id": record.source_record_id,
            "content_hash": content_hash,
        }

        if existing is not None:
            prev_meta = existing.metadata_json or {}
            prev_hash = prev_meta.get("content_hash")
            if prev_hash == content_hash:
                # Backfill new metadata fields (e.g., published_date/state/city) without re-embedding
                meta_keys = ("published_date", "state_slug", "state_name", "city_slug", "city_name", "source_updated_at")
                if any(prev_meta.get(k) != merged_meta.get(k) for k in meta_keys):
                    existing.metadata_json = merged_meta
                    stats["updated"] += 1
                else:
                    stats["skipped"] += 1
                continue

            # Update parent metadata and replace old chunks cleanly
            existing.title = record.title
            existing.access_level = record.access_level
            existing.owner_user_id = record.owner_user_id
            existing.metadata_json = merged_meta
            await session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == existing.id)
            )
            doc_record = existing
            stats["updated"] += 1
        else:
            doc_record = Document(
                tenant_id=record.tenant_id,
                title=record.title,
                source_type="db_record",
                access_level=record.access_level,
                owner_user_id=record.owner_user_id,
                metadata_json=merged_meta,
            )
            session.add(doc_record)
            await session.flush()
            stats["inserted"] += 1

        # Build LangChain-compatible input and chunk with source traceability
        from langchain_core.documents import Document as LCDocument

        raw_doc = LCDocument(
            page_content=f"{record.title}\n\n{record.body}".strip(),
            metadata={
                **(record.metadata or {}),
                "source": source_key,
                "source_type": "db_record",
                "source_table": record.source_table,
                "source_record_id": record.source_record_id,
                "page_number": None,
            },
        )
        chunks = chunk_documents([raw_doc], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            continue

        vectors = await embeddings_client.aembed_documents([c.page_content for c in chunks])
        if len(vectors[0]) != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch for {source_key}: "
                f"got {len(vectors[0])}, expected {expected_dim}"
            )

        chunk_rows = [
            DocumentChunk(
                document_id=doc_record.id,
                tenant_id=record.tenant_id,
                chunk_index=chunk.metadata.get("chunk_index", idx),
                page_number=None,
                content=chunk.page_content,
                metadata_json=chunk.metadata,
                embedding=vector,
            )
            for idx, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        session.add_all(chunk_rows)
        stats["chunks_written"] += len(chunk_rows)

    await session.commit()
    return stats
