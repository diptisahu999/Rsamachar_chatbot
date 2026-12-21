"""FastAPI application for the Rsamachar AI News Chatbot and Web UI."""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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
from app.search_engine import ArticleSearchEngine, detect_intent, detect_language

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(
    settings: Settings | None = None,
    article_service: ArticleService | None = None,
    llm_service: LLMService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    art_svc = article_service or ArticleService(cfg)
    search_engine = ArticleSearchEngine()
    llm_svc = llm_service or LLMService(cfg)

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
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        articles = await art_svc.get_articles()
        return HealthResponse(
            status="ok",
            article_count=len(articles),
            feed_source=art_svc.feed_source,
            cache_age_seconds=art_svc.cache_age_seconds,
            llm_active_provider=llm_svc.active_provider(),
        )

    @app.get("/api/articles", response_model=list[ArticleCard])
    async def list_articles(
        category: str | None = Query(default=None),
        breaking: bool = Query(default=False),
        live: bool = Query(default=False),
        q: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> list[ArticleCard]:
        articles = await art_svc.get_articles()
        if q and q.strip():
            ranked = search_engine.search(
                articles,
                query=q.strip(),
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
        return [search_engine.to_card(art) for art in filtered[:limit]]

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
        )

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        articles = await art_svc.get_articles()
        query = payload.message.strip()
        language = detect_language(query, override=payload.language)
        intent, target_category = detect_intent(query, category_filter=payload.category)

        if intent in {"greeting", "help"}:
            reply, suggestions = search_engine.build_extractive_reply(
                query=query,
                intent=intent,
                language=language,
                articles=articles,
                matched=[],
            )
            return ChatResponse(
                reply=reply,
                articles=[],
                suggestions=suggestions,
                mode="hybrid-search",
                intent=intent,
                detected_language=language,
                source=art_svc.feed_source,
            )

        if intent == "breaking":
            matched_arts = [a for a in articles if a.is_breaking]
            if not matched_arts:
                matched_arts = articles[:4]
            matched = [(a, 1.0) for a in matched_arts[:4]]
        elif intent == "live":
            matched_arts = [a for a in articles if a.is_live_blog]
            matched = [(a, 1.0) for a in matched_arts[:4]]
        elif intent == "category" and target_category:
            matched_arts = [a for a in articles if a.category.slug.lower() == target_category.lower()]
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

        matched_articles = [art for art, _ in matched]
        cards = [search_engine.to_card(art, score) for art, score in matched]

        # Try optional LLM RAG when enabled & configured; otherwise use smart extractive reply.
        mode = "hybrid-search"
        reply: str | None = None
        if payload.use_llm and matched_articles:
            llm_result = await llm_svc.generate_answer(
                query=query,
                articles=matched_articles,
                language=language,
                history=payload.history,
            )
            if llm_result is not None:
                reply, mode = llm_result

        extractive_reply, suggestions = search_engine.build_extractive_reply(
            query=query,
            intent=intent,
            language=language,
            articles=articles,
            matched=matched,
            category_slug=target_category,
        )
        if reply is None:
            reply = extractive_reply

        return ChatResponse(
            reply=reply,
            articles=cards,
            suggestions=suggestions,
            mode=mode,
            intent=intent,
            detected_language=language,
            source=art_svc.feed_source,
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, reload=True)
