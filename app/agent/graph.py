"""LangGraph StateGraph assembly for the Hybrid AI Agent."""

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph
from app.agent.nodes import (
    api_executor_node,
    database_retriever_node,
    evidence_evaluator_node,
    fallback_router_node,
    query_analyzer_node,
    rag_retriever_node,
    response_generator_node,
    source_router_node,
    web_search_node,
)
from app.agent.routing import (
    route_after_analysis,
    route_after_evaluation,
    route_after_fallback,
)
from app.agent.state import AgentState
from app.services.api_client import ExternalApiClient


def build_agent_graph(
    *,
    api_client: ExternalApiClient | None = None,
    tool_llm: Any | None = None,
    classifier_llm: Any | None = None,
    generator_llm: Any | None = None,
    api_only: bool = False,
    fast_api: bool = False,
):
    """Compile the 9-node hybrid routing and fallback graph."""
    graph = StateGraph(AgentState)

    analyzer_node = (
        partial(query_analyzer_node, classifier_llm=classifier_llm, api_only=api_only)
        if classifier_llm is not None or api_only
        else query_analyzer_node
    )
    api_node = (
        partial(api_executor_node, api_client=api_client, tool_llm=tool_llm, fast_api=fast_api)
        if api_client is not None or tool_llm is not None or fast_api
        else api_executor_node
    )
    generator_node = (
        partial(response_generator_node, generator_llm=generator_llm)
        if generator_llm is not None
        else response_generator_node
    )

    graph.add_node("query_analyzer", analyzer_node)
    graph.add_node("source_router", source_router_node)
    graph.add_node("api_executor", api_node)
    graph.add_node("database_retriever", database_retriever_node)
    graph.add_node("rag_retriever", rag_retriever_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("evidence_evaluator", evidence_evaluator_node)
    graph.add_node("fallback_router", fallback_router_node)
    graph.add_node("response_generator", generator_node)

    graph.add_edge(START, "query_analyzer")
    graph.add_edge("query_analyzer", "source_router")

    graph.add_conditional_edges(
        "source_router",
        route_after_analysis,
        {
            "api_executor": "api_executor",
            "database_retriever": "database_retriever",
            "rag_retriever": "rag_retriever",
            "web_search": "web_search",
            "response_generator": "response_generator",
        },
    )

    for node_name in ("api_executor", "database_retriever", "rag_retriever", "web_search"):
        graph.add_edge(node_name, "evidence_evaluator")

    graph.add_conditional_edges(
        "evidence_evaluator",
        route_after_evaluation,
        {
            "fallback_router": "fallback_router",
            "response_generator": "response_generator",
        },
    )

    graph.add_conditional_edges(
        "fallback_router",
        route_after_fallback,
        {
            "api_executor": "api_executor",
            "rag_retriever": "rag_retriever",
            "web_search": "web_search",
            "response_generator": "response_generator",
        },
    )

    graph.add_edge("response_generator", END)
    return graph.compile()
