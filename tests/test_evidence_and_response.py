"""Unit tests for Phase 8 citation extraction, evidence grading, and error honesty."""

import pytest
from app.agent.nodes import (
    _extract_citations,
    evidence_evaluator_node,
    response_generator_node,
)


def test_extract_citations_preserves_rag_and_web_locators():
    results = {
        "rag": {
            "chunks": [
                {"document_id": 42, "page_number": 3, "title": "Editorial Guidelines", "content": "..."}
            ]
        },
        "web_search": {
            "results": [
                {"title": "Live Report", "url": "https://example.com/report", "content": "..."}
            ]
        },
    }
    citations = _extract_citations(results)
    assert len(citations) == 2
    assert citations[0]["locator"] == "doc:42#page=3"
    assert citations[1]["locator"] == "https://example.com/report"


@pytest.mark.asyncio
async def test_evaluator_reports_error_instead_of_empty():
    state = {
        "category": "APPLICATION_DATA",
        "source_results": {},
        "tool_errors": [{"source": "api", "code": "TIMEOUT"}],
    }
    verdict = await evidence_evaluator_node(state)
    assert verdict["evidence_sufficient"] is False
    assert "TIMEOUT" in verdict["evidence_reason"]


@pytest.mark.asyncio
async def test_generator_does_not_hallucinate_missing_private_data():
    state = {
        "query": "Show today's unpublished bulletin draft",
        "category": "APPLICATION_DATA",
        "source_results": {},
        "tool_errors": [{"source": "api", "code": "BAD_GATEWAY"}],
    }
    out = await response_generator_node(state)
    assert "could not retrieve" in out["final_response"].lower()
    assert "BAD_GATEWAY" in out["final_response"]
