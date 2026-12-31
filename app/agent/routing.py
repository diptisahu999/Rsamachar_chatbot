"""LangGraph conditional edge functions for fan-out, retry, and fallback."""

from typing import Literal
from langgraph.types import Send
from app.agent.state import AgentState, SourceName

# Maps logical source names to registered LangGraph node names
SOURCE_TO_NODE: dict[SourceName, str] = {
    "api": "api_executor",
    "database": "database_retriever",
    "rag": "rag_retriever",
    "web_search": "web_search",
}


def route_after_analysis(state: AgentState) -> list[Send] | Literal["response_generator"]:
    """Fan out to selected retrieval nodes in parallel, or skip to generation for GENERAL."""
    category = state.get("category", "GENERAL")
    sources = state.get("selected_sources") or []

    if category == "GENERAL" or not sources:
        return "response_generator"

    # Deduplicate while preserving order for deterministic fan-out
    ordered_unique = list(dict.fromkeys(sources))
    return [
        Send(SOURCE_TO_NODE[src], {**state, "active_source": src})
        for src in ordered_unique
        if src in SOURCE_TO_NODE
    ]


def route_after_evaluation(state: AgentState) -> Literal["fallback_router", "response_generator"]:
    """Proceed to response generation if evidence is sufficient or fallback budget is exhausted."""
    if state.get("evidence_sufficient", False):
        return "response_generator"

    fallback_count = state.get("fallback_count", 0)
    max_fallbacks = state.get("max_fallbacks", 2)
    if fallback_count >= max_fallbacks:
        return "response_generator"

    return "fallback_router"


def route_after_fallback(state: AgentState) -> Literal["api_executor", "rag_retriever", "web_search", "response_generator"]:
    """Pick the next untried fallback source so public news never sticks to one source."""
    executed = set(state.get("executed_sources") or [])
    category = state.get("category", "GENERAL")

    # Never fall back to web search for private/application/DB-only queries
    if category in {"APPLICATION_DATA", "DATABASE_QUERY"}:
        if "rag" not in executed:
            return "rag_retriever"
        return "response_generator"

    # For public news / knowledge queries, try every available source (RAG -> API -> Web)
    for candidate in ("rag", "api", "web_search"):
        if candidate not in executed:
            return SOURCE_TO_NODE[candidate]  # type: ignore[return-value]

    return "response_generator"
