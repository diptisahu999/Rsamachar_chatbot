"""FastAPI application for the Rsamachar AI News Chatbot and Web UI."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.article_service import ArticleService
from app.config import Settings, get_settings
from app.llm_service import LLMService
from app.models import (
    ArticleCard,
    CategorySummary,
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from app.search_engine import (
    CATEGORY_DISPLAY_NAMES,
    ArticleSearchEngine,
    detect_intent,
    detect_language,
    extract_remote_search_term,
)
from app.web_search import WebSearchService

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(
    settings: Settings | None = None,
    article_service: ArticleService | None = None,
    llm_service: LLMService | None = None,
    web_search_service: WebSearchService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    art_svc = article_service or ArticleService(cfg)
    search_engine = ArticleSearchEngine()
    llm_svc = llm_service or LLMService(cfg)
    web_svc = web_search_service or WebSearchService(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Warm cache on startup so first chat request is instant.
        await art_svc.get_articles()
        yield

    app = FastAPI(
        title="Rsamachar AI News Chatbot",
        description="Multilingual (Hindi, English, Hinglish) news assistant powered by Rsamachar API.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.article_service = art_svc
    app.state.search_engine = search_engine
    app.state.llm_service = llm_svc

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        articles = await art_svc.get_articles()
        return HealthResponse(
            status="ok",
            article_count=len(articles),
            feed_source=art_svc.feed_source,
            cache_age_seconds=art_svc.cache_age_seconds,
            llm_active_provider=llm_svc.active_provider(),
            llm_last_error=llm_svc.last_error,
        )

    @app.get("/api/articles", response_model=list[ArticleCard])
    async def list_articles(
        category: str | None = Query(default=None),
        breaking: bool = Query(default=False),
        live: bool = Query(default=False),
        q: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> list[ArticleCard]:
        search_term = (search or q or "").strip()
        articles = await art_svc.get_articles()

        if search_term:
            # Query live API ?search= as well when live feed is active, and merge with cached articles.
            if art_svc.feed_source == "live_api":
                remote_hits = await art_svc.search_remote(search=search_term, limit=limit, offset=offset)
                if remote_hits:
                    seen_ids = {a.id for a in remote_hits}
                    articles = remote_hits + [a for a in articles if a.id not in seen_ids]
            ranked = search_engine.search(
                articles,
                query=search_term,
                category_slug=category,
                only_breaking=breaking,
                only_live=live,
                top_k=limit,
            )
            return [search_engine.to_card(art, score) for art, score in ranked]

        filtered = [
            art
            for art in articles
            if (not category or art.category.slug.lower() == category.lower())
            and (not breaking or art.is_breaking)
            and (not live or art.is_live_blog)
        ]
        return [search_engine.to_card(art) for art in filtered[offset : offset + limit]]

    @app.get("/api/categories", response_model=list[CategorySummary])
    async def list_categories() -> list[CategorySummary]:
        articles = await art_svc.get_articles()
        counts: Counter[tuple[str, str]] = Counter()
        for art in articles:
            counts[(art.category.name, art.category.slug)] += 1
        return [
            CategorySummary(name=name, slug=slug, count=count)
            for (name, slug), count in counts.most_common()
        ]

    @app.post("/api/refresh", response_model=HealthResponse)
    async def refresh_articles() -> HealthResponse:
        articles = await art_svc.get_articles(force_refresh=True)
        return HealthResponse(
            status="ok",
            article_count=len(articles),
            feed_source=art_svc.feed_source,
            cache_age_seconds=art_svc.cache_age_seconds,
            llm_active_provider=llm_svc.active_provider(),
            llm_last_error=llm_svc.last_error,
        )

    async def _prepare_chat_context(payload: ChatRequest) -> dict:
        """Shared retrieval + fallback preparation for /api/chat and /api/chat/stream."""
        articles = await art_svc.get_articles()
        query = payload.message.strip()
        language = detect_language(query, override=payload.language)
        intent, target_category = detect_intent(query, category_filter=payload.category)

        if intent in {"greeting", "help"}:
            extractive_reply, suggestions = search_engine.build_extractive_reply(
                query=query,
                intent=intent,
                language=language,
                articles=articles,
                matched=[],
            )
            return {
                "query": query,
                "language": language,
                "intent": intent,
                "articles": [],
                "cards": [],
                "web_results": [],
                "suggestions": suggestions,
                "fallback_reply": extractive_reply,
                "fallback_mode": "hybrid-search",
                "source": art_svc.feed_source,
                "skip_llm": True,
            }

        if intent == "breaking":
            matched_arts = [a for a in articles if a.is_breaking] or articles[:4]
            matched = [(a, 1.0) for a in matched_arts[:4]]
        elif intent == "live":
            matched_arts = [a for a in articles if a.is_live_blog]
            matched = [(a, 1.0) for a in matched_arts[:4]]
        elif intent == "category" and target_category:
            matched_arts = [a for a in articles if a.category.slug.lower() == target_category.lower()]
            if not matched_arts:
                # Query remote Rsamachar API by category slug and Hindi name when category isn't in cache.
                cat_hi = CATEGORY_DISPLAY_NAMES.get(target_category.lower(), target_category)
                remote_hits = await art_svc.search_remote(search=target_category, limit=10, offset=0)
                if not remote_hits and cat_hi != target_category:
                    remote_hits = await art_svc.search_remote(search=cat_hi, limit=10, offset=0)
                if remote_hits:
                    cat_filtered = [
                        a for a in remote_hits if a.category.slug.lower() == target_category.lower()
                    ]
                    matched_arts = cat_filtered or remote_hits
            matched = [(a, 1.0) for a in matched_arts[:4]]
        elif intent == "latest":
            matched_arts = articles[:4]
            if target_category:
                matched_arts = [a for a in articles if a.category.slug.lower() == target_category.lower()][:4]
            matched = [(a, 1.0) for a in matched_arts]
        else:
            matched = search_engine.search(
                articles,
                query=query,
                category_slug=target_category,
                top_k=4,
            )
            # If local cache had no strong match, query the live Rsamachar ?search= API directly.
            if not matched or matched[0][1] < 1.0:
                remote_term = extract_remote_search_term(query)
                remote_hits = await art_svc.search_remote(search=remote_term, limit=10, offset=0)
                if remote_hits:
                    if target_category:
                        remote_hits = [
                            a for a in remote_hits if a.category.slug.lower() == target_category.lower()
                        ]
                    if remote_hits:
                        # Trust the Rsamachar API's own ?search= matches directly.
                        matched = [(a, 2.0) for a in remote_hits[:4]]

        matched_articles = [art for art, _ in matched]
        cards = [search_engine.to_card(art, score) for art, score in matched]
        source_label = art_svc.feed_source

        # Only invoke Web Search + LLM when Rsamachar API did NOT return any matching article.
        web_results = []
        should_use_llm = False
        if not matched_articles and intent in {"search", "category"}:
            should_use_llm = True
            if cfg.enable_web_search:
                web_query = query
                if intent == "category" and target_category:
                    cat_hi = CATEGORY_DISPLAY_NAMES.get(target_category.lower(), target_category)
                    web_query = f"{target_category} {cat_hi} news"
                web_results = await web_svc.search(query=web_query, language=language)
                if web_results:
                    matched_articles = web_svc.to_articles(web_results)
                    cards = web_svc.to_cards(web_results)
                    source_label = "web_search"

        extractive_reply, suggestions = search_engine.build_extractive_reply(
            query=query,
            intent=intent,
            language=language,
            articles=articles,
            matched=matched,
            category_slug=target_category,
        )
        fallback_reply = web_svc.format_fallback_reply(query, web_results, language) if web_results else extractive_reply
        fallback_mode = "web-search" if web_results else "rsamachar-api"

        return {
            "query": query,
            "language": language,
            "intent": intent,
            "articles": matched_articles,
            "cards": cards,
            "web_results": web_results,
            "suggestions": suggestions,
            "fallback_reply": fallback_reply,
            "fallback_mode": fallback_mode,
            "source": source_label,
            "skip_llm": not should_use_llm,
        }

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        ctx = await _prepare_chat_context(payload)
        mode = ctx["fallback_mode"]
        reply: str | None = None

        if payload.use_llm and not ctx["skip_llm"]:
            llm_result = await llm_svc.generate_answer(
                query=ctx["query"],
                articles=ctx["articles"],
                language=ctx["language"],
                history=payload.history,
            )
            if llm_result is not None:
                reply, llm_provider = llm_result
                mode = f"{llm_provider}+web" if ctx["web_results"] else llm_provider

        return ChatResponse(
            reply=reply or ctx["fallback_reply"],
            articles=ctx["cards"],
            suggestions=ctx["suggestions"],
            mode=mode,
            intent=ctx["intent"],
            detected_language=ctx["language"],
            source=ctx["source"],
        )

    @app.post("/api/chat/stream")
    async def chat_stream(payload: ChatRequest) -> StreamingResponse:
        """Stream chat responses incrementally over Server-Sent Events (SSE)."""
        ctx = await _prepare_chat_context(payload)

        def sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def event_generator():
            cards_payload = [card.model_dump() for card in ctx["cards"]]
            yield sse(
                "start",
                {
                    "intent": ctx["intent"],
                    "detected_language": ctx["language"],
                    "source": ctx["source"],
                    "articles": cards_payload,
                },
            )

            mode = ctx["fallback_mode"]
            streamed_any = False

            if payload.use_llm and not ctx["skip_llm"] and llm_svc.active_provider():
                provider = llm_svc.active_provider()
                try:
                    async for chunk in llm_svc.stream_answer(
                        query=ctx["query"],
                        articles=ctx["articles"],
                        language=ctx["language"],
                        history=payload.history,
                    ):
                        if chunk:
                            streamed_any = True
                            yield sse("delta", {"text": chunk})
                    if streamed_any and provider:
                        mode = f"{provider}+web" if ctx["web_results"] else provider
                except Exception:
                    streamed_any = False

            if not streamed_any:
                # Stream fallback reply in small chunks so SSE frames flush incrementally.
                fallback_text = ctx["fallback_reply"]
                words = fallback_text.split(" ")
                chunk_size = 2
                for idx in range(0, len(words), chunk_size):
                    piece = " ".join(words[idx : idx + chunk_size])
                    if idx + chunk_size < len(words):
                        piece += " "
                    yield sse("delta", {"text": piece})
                    await asyncio.sleep(0.025)

            yield sse(
                "done",
                {
                    "mode": mode,
                    "intent": ctx["intent"],
                    "detected_language": ctx["language"],
                    "source": ctx["source"],
                    "articles": cards_payload,
                    "suggestions": ctx["suggestions"],
                },
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, reload=True)
