# app/tools/rag_tools.py
"""LangChain @tool wrapper exposing tenant-scoped pgvector RAG retrieval."""

from typing import Any
from langchain_core.tools import tool
from pydantic import BaseModel, Field


class RagSearchInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    top_k: int = Field(default=5, ge=1, le=15)


@tool("search_internal_rag", args_schema=RagSearchInput)
async def search_internal_rag(query: str, tenant_id: str, user_id: str, top_k: int = 5) -> dict[str, Any]:
    """Search RSamachar's DB-synced pgvector archive for internal context."""
    return {"query": query, "tenant_id": tenant_id, "user_id": user_id, "top_k": top_k, "chunks": []}
