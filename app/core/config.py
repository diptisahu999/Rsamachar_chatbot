from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Hybrid AI Agent"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = Field(
        default="postgresql+asyncpg://postgres:1234@localhost:5432/rsamachar_db"
    )
    db_pool_size: int = 10
    db_max_overflow: int = 20

    llm_provider: str = "gemini"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    llm_base_url: str = ""

    embedding_provider: str = "gemini"
    embedding_model: str = "text-embedding-004"
    embedding_dimensions: int = 768
    embedding_api_key: str = ""
    embedding_base_url: str = ""

    rag_enabled: bool = False
    rag_sync_enabled: bool = False
    rag_sync_interval_minutes: int = 60  # Dynamic interval (default: 1 hour)
    rag_sync_batch_size: int = 50
    rag_default_tenant_id: str = "rsamachar-prod"
    rag_source_type: str = "api"  # "api" | "mysql"

    # Read-only Source MySQL credentials (used when RAG_SOURCE_TYPE=mysql)
    source_mysql_host: str = ""
    source_mysql_port: int = 3306
    source_mysql_user: str = ""
    source_mysql_password: str = ""
    source_mysql_database: str = ""
    source_mysql_table: str = "articles"
    source_mysql_id_col: str = "id"
    source_mysql_title_col: str = "title"
    source_mysql_body_col: str = "description"
    source_mysql_url_col: str = ""
    source_mysql_thumbnail_col: str = ""
    source_mysql_category_col: str = ""
    source_mysql_published_col: str = ""
    source_mysql_updated_col: str = ""

    tavily_api_key: str = ""
    web_search_enabled: bool = True
    langsmith_api_key: str = ""
    langsmith_tracing: bool = False

    # rsamachar_api_base_url: str = "http://192.168.1.235:8000"
    rsamachar_api_base_url: str = "https://test-admin.rsamachar.com"   
    rsamachar_api_path: str = "/api/v1/py-articles-list"
    rsamachar_api_token: str = ""

    secret_key: str = "change-me-in-production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
