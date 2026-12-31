# app/api/routes/documents.py
"""Tenant-scoped endpoints for inspecting DB-synced RAG documents."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_auth_context, get_db
from app.core.security import RequestContext
from app.database.models import Document
from app.services.document_service import DocumentService

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.get("")
async def list_documents(
    ctx: RequestContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    docs = await service.list_accessible_documents(tenant_id=ctx.tenant_id, user_id=ctx.user_id)
    return {
        "documents": [
            {
                "id": d.id,
                "title": d.title,
                "source_type": d.source_type,
                "access_level": d.access_level,
            }
            for d in docs
        ]
    }


@router.get("/{document_id}")
async def get_document(
    document_id: int,
    ctx: RequestContext = Depends(get_auth_context),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Document).where(Document.id == document_id, Document.tenant_id == ctx.tenant_id)
    doc = (await db.execute(stmt)).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return {
        "id": doc.id,
        "title": doc.title,
        "source_type": doc.source_type,
        "access_level": doc.access_level,
        "metadata": doc.metadata_json,
    }
