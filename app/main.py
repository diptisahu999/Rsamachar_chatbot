import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.api.routes.articles import router as articles_router
from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router
from app.api.routes.rag import router as rag_router
from app.api.routes.tools import router as tools_router
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging
from app.database.connection import engine
from app.rag.scheduler import rag_scheduler

settings = get_settings()
configure_logging(settings.log_level)
_logger = logging.getLogger(__name__)


async def _warmup_local_embeddings() -> None:
    """Pre-load the local embedding model in a background thread without blocking startup."""
    try:
        from app.rag.embeddings import get_embeddings_client

        await asyncio.to_thread(get_embeddings_client)
        _logger.info("Local embedding model pre-warmed (%s)", settings.embedding_model)
    except Exception as exc:
        _logger.warning("Local embedding warmup skipped: %s: %s", type(exc).__name__, exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    warmup_task: asyncio.Task[None] | None = None
    if (
        settings.rag_enabled
        and settings.embedding_provider.lower().strip() == "huggingface"
        and not settings.embedding_api_key.strip()
    ):
        warmup_task = asyncio.create_task(_warmup_local_embeddings(), name="embedding_warmup")
    if settings.rag_sync_enabled:
        rag_scheduler.start()
    yield
    if warmup_task is not None and not warmup_task.done():
        warmup_task.cancel()
    await rag_scheduler.stop()
    await engine.dispose()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:9001",
        "http://127.0.0.1:9001",
        "https://rsamacharagent.frontend.techvizor.in",
    ],
    allow_origin_regex=(
        r"^http://(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}):3000$"
    ),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health_router)
app.include_router(tools_router)
app.include_router(articles_router)
app.include_router(rag_router)
app.include_router(chat_router)


@app.exception_handler(AppError)
async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
    )
 