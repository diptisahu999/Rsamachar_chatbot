"""Tests for Phase 6 LangGraph routing, fallback boundaries, and general bypass."""

import pytest
from app.agent.executor import AgentExecutor
from app.agent.routing import route_after_fallback


@pytest.mark.asyncio
async def test_general_query_skips_retrieval_nodes():
    executor = AgentExecutor()
    result = await executor.invoke(
        query="Explain what inflation means",
        user_id="u1",
        tenant_id="rsamachar-prod",
        request_id="req-1",
    )
    assert result["category"] == "GENERAL"
    assert result["executed_sources"] == []
    assert result["final_response"]


@pytest.mark.asyncio
async def test_application_query_routes_to_api():
    executor = AgentExecutor()
    result = await executor.invoke(
        query="Show latest breaking bulletins",
        user_id="u1",
        tenant_id="rsamachar-prod",
        request_id="req-2",
    )
    assert result["category"] == "APPLICATION_DATA"
    assert "api" in result["executed_sources"]


def test_private_api_query_never_falls_back_to_web_search():
    state = {
        "category": "APPLICATION_DATA",
        "executed_sources": ["api", "rag"],
    }
    assert route_after_fallback(state) == "response_generator"


def test_public_knowledge_falls_back_across_all_sources():
    assert route_after_fallback({"category": "INTERNAL_KNOWLEDGE", "executed_sources": ["rag"]}) == "api_executor"
    assert route_after_fallback({"category": "INTERNAL_KNOWLEDGE", "executed_sources": ["rag", "api"]}) == "web_search"
    assert route_after_fallback({"category": "EXTERNAL_KNOWLEDGE", "executed_sources": ["web_search"]}) == "rag_retriever"
    assert route_after_fallback({"category": "EXTERNAL_KNOWLEDGE", "executed_sources": ["web_search", "rag"]}) == "api_executor"
    assert route_after_fallback({"category": "INTERNAL_KNOWLEDGE", "executed_sources": ["rag", "api", "web_search"]}) == "response_generator"


@pytest.mark.asyncio
async def test_date_fallback_triggers_other_sources():
    from app.agent.nodes import evidence_evaluator_node

    state = {
        "query": "bihar ka 20 tarikh ka accident",
        "category": "INTERNAL_KNOWLEDGE",
        "executed_sources": ["rag"],
        "source_results": {
            "rag": {
                "status": "ok",
                "date_fallback": True,
                "requested_date": "2026-12-20",
                "chunks": [{"title": "Closest story", "content": "Weather alert"}],
            }
        },
        "tool_errors": [],
    }
    verdict = await evidence_evaluator_node(state)
    assert verdict["evidence_sufficient"] is False


@pytest.mark.asyncio
async def test_unrelated_location_or_stale_rag_falls_back_to_web_search():
    from app.agent.nodes import evidence_evaluator_node

    # 1. API/RAG returned unrelated Bigg Boss article for "surat ki latest news" -> must fall back
    unrelated = {
        "query": "surat ki latest news",
        "rewritten_query": "surat ki latest news",
        "category": "INTERNAL_KNOWLEDGE",
        "executed_sources": ["rag", "api"],
        "source_results": {
            "api": {"items": [{"articles": [{"id": 1, "title": "Bigg Boss 20 Winner"}]}]}
        },
        "tool_errors": [],
    }
    v1 = await evidence_evaluator_node(unrelated)
    assert v1["evidence_sufficient"] is False

    # 2. RAG matched Surat but only has old (>2 days) stories for "latest" query -> must check live/web
    stale_surat = {
        "query": "surat ki latest news",
        "rewritten_query": "surat ki latest news",
        "category": "INTERNAL_KNOWLEDGE",
        "executed_sources": ["rag"],
        "source_results": {
            "rag": {
                "chunks": [
                    {
                        "title": "सूरत के पांडेसरा में आग",
                        "content": "...",
                        "metadata": {"city_slug": "surat", "state_slug": "gujarat", "published_date": "2026-12-22"},
                    }
                ]
            }
        },
        "tool_errors": [],
    }
    v2 = await evidence_evaluator_node(stale_surat)
    assert v2["evidence_sufficient"] is False
