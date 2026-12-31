"""FastAPI endpoints for invoking and streaming the Hybrid AI Agent."""

import json
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk
from pydantic import BaseModel, Field

from app.agent.executor import AgentExecutor
from app.agent.llm import build_optional_llm
from app.agent.nodes import _extract_message_text
from app.api.dependencies import get_auth_context
from app.core.config import get_settings
from app.core.security import RequestContext
from app.services.api_client import build_default_api_client

router = APIRouter(prefix="/api/v1", tags=["agent"])
_settings = get_settings()
_api_client = build_default_api_client(_settings)
_llm = build_optional_llm(_settings)
_hybrid_enabled = _settings.rag_enabled or (_settings.web_search_enabled and bool(_settings.tavily_api_key.strip()))
_executor = AgentExecutor(
    api_client=_api_client,
    tool_llm=_llm,
    classifier_llm=None,  # Uses fast zero-latency heuristic routing (avoids extra LLM call)
    generator_llm=_llm,
    api_only=not _hybrid_enabled,
    fast_api=True,
    max_fallbacks=2 if _hybrid_enabled else 0,
)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=20000)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=128)
    language: Literal["auto", "hi", "en", "hinglish"] = "auto"
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class ChatResponse(BaseModel):
    request_id: str
    category: str
    answer: str
    articles: list[dict[str, Any]] = Field(default_factory=list)
    videos: list[dict[str, Any]] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    sources_executed: list[str] = Field(default_factory=list)
    detected_language: str = "en"
    mode: str = ""
    source: str = "rsamachar_api"
    errors: list[dict[str, Any]] = Field(default_factory=list)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    ctx: RequestContext = Depends(get_auth_context),
) -> ChatResponse:
    """Run the hybrid LangGraph agent and return the grounded answer with cards, videos, and citations."""
    request_id = str(uuid.uuid4())
    result = await _executor.invoke(
        query=payload.query,
        user_id=ctx.user_id,
        tenant_id=ctx.tenant_id,
        request_id=request_id,
        language=payload.language,
        history=[t.model_dump() for t in payload.history],
    )
    used = result.get("sources_used")
    sources = used if isinstance(used, list) else result.get("executed_sources", [])
    return ChatResponse(
        request_id=request_id,
        category=result.get("category", "GENERAL"),
        answer=result.get("final_response", ""),
        articles=result.get("articles", []),
        videos=result.get("videos", []),
        suggestions=result.get("suggestions", []),
        citations=result.get("citations", []),
        sources_executed=sources,
        detected_language=result.get("detected_language", "en"),
        mode=result.get("mode", ""),
        source="+".join(sources) if sources else "none",
        errors=result.get("tool_errors", []),
    )


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    ctx: RequestContext = Depends(get_auth_context),
) -> StreamingResponse:
    """Stream status updates, LLM tokens, and structured card/video metadata over SSE."""
    request_id = str(uuid.uuid4())
    history_dicts = [t.model_dump() for t in payload.history]

    async def event_generator():
        streamed_text = False
        pending_buf = ""
        final_meta: dict[str, Any] = {
            "request_id": request_id,
            "articles": [],
            "videos": [],
            "citations": [],
            "suggestions": [],
            "sources_executed": [],
            "detected_language": "en",
            "mode": "",
            "category": "GENERAL",
            "source": "none",
            "errors": [],
        }

        try:
            async for mode, data in _executor.stream(
                query=payload.query,
                user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                request_id=request_id,
                language=payload.language,
                history=history_dicts,
                stream_mode=["custom", "messages", "updates"],
            ):
                if mode == "custom":
                    if isinstance(data, dict) and "token" in data:
                        tok = data.get("token") or ""
                        if tok:
                            streamed_text = True
                            yield f"event: token\ndata: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                    else:
                        yield f"event: status\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                elif mode == "messages":
                    chunk, metadata = data
                    if (metadata or {}).get("langgraph_node") != "response_generator":
                        continue
                    if isinstance(chunk, AIMessageChunk) and chunk.content:
                        text = _extract_message_text(chunk.content)
                        if text:
                            # Buffer tail briefly so a trailing `FOLLOWUPS:` line never flashes in the UI
                            pending_buf += text
                            marker_idx = pending_buf.upper().find("FOLLOWUPS:")
                            if marker_idx != -1:
                                safe_prefix = pending_buf[:marker_idx]
                                if safe_prefix:
                                    streamed_text = True
                                    yield f"event: token\ndata: {json.dumps({'token': safe_prefix}, ensure_ascii=False)}\n\n"
                                pending_buf = pending_buf[marker_idx:]
                            elif len(pending_buf) > 24:
                                flush = pending_buf[:-24]
                                pending_buf = pending_buf[-24:]
                                streamed_text = True
                                yield f"event: token\ndata: {json.dumps({'token': flush}, ensure_ascii=False)}\n\n"
                elif mode == "updates" and isinstance(data, dict):
                    if "query_analyzer" in data and isinstance(data["query_analyzer"], dict):
                        qa = data["query_analyzer"]
                        final_meta["category"] = qa.get("category", final_meta["category"])
                        final_meta["detected_language"] = qa.get("detected_language", final_meta["detected_language"])
                    for src_node in ("api_executor", "rag_retriever", "web_search", "database_retriever"):
                        if src_node in data and isinstance(data[src_node], dict):
                            node_out = data[src_node]
                            if node_out.get("executed_sources"):
                                final_meta["sources_executed"] = list(
                                    dict.fromkeys([*final_meta["sources_executed"], *node_out["executed_sources"]])
                                )
                            if node_out.get("tool_errors"):
                                final_meta["errors"] = [*final_meta["errors"], *node_out["tool_errors"]]
                    if "response_generator" in data and isinstance(data["response_generator"], dict):
                        rg = data["response_generator"]
                        # Flush any non-FOLLOWUPS tail buffered during streaming
                        if pending_buf:
                            cut = pending_buf.upper().find("FOLLOWUPS:")
                            tail = pending_buf[:cut] if cut != -1 else pending_buf
                            if tail.strip():
                                streamed_text = True
                                yield f"event: token\ndata: {json.dumps({'token': tail}, ensure_ascii=False)}\n\n"
                            pending_buf = ""
                        if not streamed_text and rg.get("final_response"):
                            streamed_text = True
                            yield f"event: token\ndata: {json.dumps({'token': rg['final_response']}, ensure_ascii=False)}\n\n"
                        if isinstance(rg.get("sources_used"), list):
                            final_meta["sources_executed"] = rg["sources_used"]
                        final_meta["final_response"] = rg.get("final_response", "")
                        final_meta["articles"] = rg.get("articles", [])
                        final_meta["videos"] = rg.get("videos", [])
                        final_meta["citations"] = rg.get("citations", [])
                        final_meta["suggestions"] = rg.get("suggestions", [])
                        final_meta["detected_language"] = rg.get("detected_language", final_meta["detected_language"])
                        final_meta["mode"] = rg.get("mode", "")
        except Exception as exc:
            err_msg = f"Unable to complete request ({type(exc).__name__}): {str(exc)[:180]}"
            yield f"event: token\ndata: {json.dumps({'token': err_msg}, ensure_ascii=False)}\n\n"
            final_meta["mode"] = "error"
            final_meta["errors"].append({"source": "stream", "code": type(exc).__name__, "message": str(exc)[:200]})

        final_meta["source"] = "+".join(final_meta["sources_executed"]) if final_meta["sources_executed"] else "none"
        yield f"event: meta\ndata: {json.dumps(final_meta, ensure_ascii=False)}\n\n"
        yield f"event: done\ndata: {json.dumps({'request_id': request_id}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
