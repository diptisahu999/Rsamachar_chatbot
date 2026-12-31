"""Service coordinating DB-synced RAG documents and tenant-scoped CRUD operations."""

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppError
from app.database.models import Document
from app.database.repositories import DocumentRepository
from app.rag.db_sync import SourceRecord, sync_records_to_pgvector


class DocumentService:
    """Application-facing facade over RAG document repositories and DB sync."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._repo = DocumentRepository(session)

    async def list_accessible_documents(
        self,
        *,
        tenant_id: str,
        user_id: str,
    ) -> list[Document]:
        """List all documents the authenticated user is authorized to access."""
        return await self._repo.list_for_tenant(tenant_id=tenant_id, user_id=user_id)

    async def get_document(
        self,
        *,
        document_id: int,
        tenant_id: str,
        user_id: str,
    ) -> Document:
        """Fetch a single document enforcing tenant and private-owner ACLs."""
        stmt = (
            select(Document)
            .where(Document.id == document_id, Document.tenant_id == tenant_id)
            .where(
                (Document.access_level.in_(["tenant", "public"]))
                | (
                    (Document.access_level == "private")
                    & (Document.owner_user_id == user_id)
                )
            )
        )
        doc = (await self._session.execute(stmt)).scalar_one_or_none()
        if doc is None:
            raise AppError(
                f"Document {document_id} not found",
                status_code=404,
                code="DOCUMENT_NOT_FOUND",
            )
        return doc

    async def delete_document(
        self,
        *,
        document_id: int,
        tenant_id: str,
        user_id: str,
    ) -> None:
        """Delete a document (and cascade its chunks) if authorized."""
        doc = await self.get_document(
            document_id=document_id,
            tenant_id=tenant_id,
            user_id=user_id,
        )
        await self._session.delete(doc)
        await self._session.commit()

    async def sync_db_records(
        self,
        records: Sequence[SourceRecord],
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> dict[str, int]:
        """Sync normalized records from the external DB into pgvector."""
        return await sync_records_to_pgvector(
            session=self._session,
            records=records,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
