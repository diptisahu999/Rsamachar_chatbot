# app/tools/database_tools.py
"""Safe parameterized PostgreSQL query tool wrappers (no raw LLM SQL)."""

from typing import Any
from langchain_core.tools import tool
from pydantic import BaseModel, Field


class ExecutionLogLookupInput(BaseModel):
    tenant_id: str = Field(..., min_length=1, max_length=128)
    limit: int = Field(default=10, ge=1, le=50)


@tool("get_recent_execution_logs", args_schema=ExecutionLogLookupInput)
async def get_recent_execution_logs(tenant_id: str, limit: int = 10) -> dict[str, Any]:
    """Return metadata summary for recent agent runs scoped to a tenant."""
    return {"tenant_id": tenant_id, "limit": limit, "rows": []}
