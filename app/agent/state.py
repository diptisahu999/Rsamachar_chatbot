"""LangGraph state schema and structured query classification models.

Separates conversation history, tenant/auth context, per-source payloads,
execution errors, and evidence evaluation so routing never confuses a failed
API call with an empty-but-valid result.
"""

from typing import Annotated, Any, Literal, TypedDict
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

QueryCategory = Literal[
    "APPLICATION_DATA",
    "DATABASE_QUERY",
    "INTERNAL_KNOWLEDGE",
    "EXTERNAL_KNOWLEDGE",
    "MULTI_SOURCE",
    "GENERAL",
]

SourceName = Literal["api", "database", "rag", "web_search"]


class QueryAnalysis(BaseModel):
    """Structured output produced by `query_analyzer`."""

    category: QueryCategory
    sources: list[SourceName] = Field(default_factory=list)
    rewritten_query: str = Field(description="Standalone search-friendly reformulation")
    reasoning: str = Field(default="")


class SourceError(BaseModel):
    """Structured error record preserved for observability and fallback routing."""

    source: SourceName
    code: str
    message: str
    retryable: bool = False


class Citation(BaseModel):
    """Normalized source reference attached to the final answer."""

    source: Literal["api", "database", "rag", "web_search", "general"]
    title: str
    locator: str | None = None  # URL, document_id+page, or endpoint name


def _merge_dicts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Reducer for parallel retrieval nodes writing distinct source keys."""
    merged = dict(left)
    merged.update(right)
    return merged


def _append_errors(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reducer for collecting errors across concurrent retrieval branches."""
    return [*left, *right]


class AgentState(TypedDict):
    """Shared state flowing through the LangGraph hybrid agent."""

    # Conversation & auth context
    messages: Annotated[list[Any], add_messages]
    query: str
    rewritten_query: str
    user_id: str
    tenant_id: str
    request_id: str
    language: str
    history: list[dict[str, str]]

    # Classification & routing
    category: QueryCategory
    selected_sources: list[SourceName]
    executed_sources: list[SourceName]

    # Retrieval payloads (merged safely during parallel fan-out)
    source_results: Annotated[dict[str, Any], _merge_dicts]
    tool_errors: Annotated[list[dict[str, Any]], _append_errors]

    # Evaluation & bounded fallback counters
    evidence_sufficient: bool
    evidence_reason: str
    retry_count: int
    fallback_count: int
    max_fallbacks: int

    # Final grounded output
    final_response: str
    sources_used: list[SourceName]
    citations: list[dict[str, Any]]
    articles: list[dict[str, Any]]
    videos: list[dict[str, Any]]
    suggestions: list[str]
    detected_language: str
    mode: str
