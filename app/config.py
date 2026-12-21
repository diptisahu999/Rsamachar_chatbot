"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for the Rsamachar chatbot service."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    rsamachar_api_url: str = "https://test-admin.rsamachar.com/api/v1/py-articles-list"
    rsamachar_api_token: str = ""
    rsamachar_api_header_name: str = ""
    rsamachar_api_header_value: str = ""
    rsamachar_api_limit: int = 20
    rsamachar_api_offset: int = 0
    article_cache_ttl_seconds: int = 300
    request_timeout_seconds: float = 10.0
    sample_articles_path: Path = BASE_DIR / "data" / "sample_articles.json"

    enable_web_search: bool = True
    web_search_max_results: int = 4
    serper_api_key: str = ""

    llm_provider: Literal["auto", "anthropic", "openai", "gemini", "none"] = "auto"
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_auth_token: str = ""
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-20250514"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    @property
    def effective_anthropic_token(self) -> str:
        """Return whichever Anthropic token/key is configured."""
        return self.anthropic_auth_token.strip() or self.anthropic_api_key.strip()

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "*"

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a list."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["*"]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
