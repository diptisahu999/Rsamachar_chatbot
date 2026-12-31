"""High-level runner for invoking and streaming the compiled LangGraph agent."""

from typing import Any
from app.agent.graph import build_agent_graph
from app.agent.state import AgentState
from app.services.api_client import ExternalApiClient


class AgentExecutor:
    """Wraps graph compilation with default tenant/fallback state initialization."""

    def __init__(
        self,
        *,
        api_client: ExternalApiClient | None = None,
        tool_llm: Any | None = None,
        classifier_llm: Any | None = None,
        generator_llm: Any | None = None,
        api_only: bool = False,
        fast_api: bool = False,
        max_fallbacks: int = 2,
    ) -> None:
        self._default_max_fallbacks = max_fallbacks
        self._graph = build_agent_graph(
            api_client=api_client,
            tool_llm=tool_llm,
            classifier_llm=classifier_llm,
            generator_llm=generator_llm,
            api_only=api_only,
            fast_api=fast_api,
        )

    def _initial_state(
        self,
        *,
        query: str,
        user_id: str,
        tenant_id: str,
        request_id: str,
        language: str = "auto",
        history: list[dict[str, str]] | None = None,
        max_fallbacks: int = 2,
    ) -> AgentState:
        return {
            "messages": [{"role": "user", "content": query}],
            "query": query,
            "rewritten_query": query,
            "user_id": user_id,
            "tenant_id": tenant_id,
            "request_id": request_id,
            "language": language,
            "history": list(history or []),
            "category": "GENERAL",
            "selected_sources": [],
            "executed_sources": [],
            "source_results": {},
            "tool_errors": [],
            "evidence_sufficient": False,
            "evidence_reason": "",
            "retry_count": 0,
            "fallback_count": 0,
            "max_fallbacks": max_fallbacks,
            "final_response": "",
            "citations": [],
            "articles": [],
            "videos": [],
            "suggestions": [],
            "detected_language": "en",
            "mode": "",
        }

    async def invoke(
        self,
        *,
        query: str,
        user_id: str,
        tenant_id: str,
        request_id: str,
        language: str = "auto",
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        state = self._initial_state(
            query=query,
            user_id=user_id,
            tenant_id=tenant_id,
            request_id=request_id,
            language=language,
            history=history,
            max_fallbacks=self._default_max_fallbacks,
        )
        return await self._graph.ainvoke(state)

    async def stream(
        self,
        *,
        query: str,
        user_id: str,
        tenant_id: str,
        request_id: str,
        language: str = "auto",
        history: list[dict[str, str]] | None = None,
        stream_mode: list[str] | None = None,
    ):
        state = self._initial_state(
            query=query,
            user_id=user_id,
            tenant_id=tenant_id,
            request_id=request_id,
            language=language,
            history=history,
            max_fallbacks=self._default_max_fallbacks,
        )
        modes = stream_mode or ["custom", "messages"]
        async for chunk in self._graph.astream(state, stream_mode=modes):
            yield chunk
