"""Pydantic data models for Rsamachar articles and chatbot API contracts."""

from typing import Literal
from pydantic import BaseModel, Field


class CategoryInfo(BaseModel):
    """Article category metadata."""

    name: str
    slug: str


class Article(BaseModel):
    """Cleaned, normalized Rsamachar article model."""

    id: int
    title: str
    color_title: str | None = None
    sub_title: str | None = None
    is_breaking: bool = False
    brief_description: str | None = None
    clean_text: str = ""
    paragraphs: list[str] = Field(default_factory=list)
    summary: str = ""
    full_url: str
    index: int = 0
    thumbnail_url: str | None = None
    image_url: str | None = None
    is_live_blog: bool = False
    live_status: str | None = None
    category: CategoryInfo


class ArticleCard(BaseModel):
    """Compact article card returned to chat clients."""

    id: int
    title: str
    summary: str
    category_name: str
    category_slug: str
    is_breaking: bool = False
    is_live_blog: bool = False
    live_status: str | None = None
    thumbnail_url: str | None = None
    image_url: str | None = None
    full_url: str
    score: float = 0.0


class ChatTurn(BaseModel):
    """Single message in conversation history."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Incoming user chat payload."""

    message: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    language: Literal["auto", "hi", "en", "hinglish"] = "auto"
    use_llm: bool = True
    category: str | None = None


class ChatResponse(BaseModel):
    """Structured chatbot response."""

    reply: str
    articles: list[ArticleCard] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    mode: str
    intent: str
    detected_language: Literal["hi", "en", "hinglish"]
    source: str


class CategorySummary(BaseModel):
    """Category item with article count."""

    name: str
    slug: str
    count: int


class HealthResponse(BaseModel):
    """Service health and feed status."""

    status: str
    article_count: int
    feed_source: str
    cache_age_seconds: float | None = None
    llm_active_provider: str | None = None
    llm_last_error: str | None = None
