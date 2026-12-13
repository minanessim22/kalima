"""Runtime configuration. Every knob is an environment variable (or .env entry)."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -- service ---------------------------------------------------------------
    app_name: str = "Rafiq Pastoral API"
    version: str = "0.5.0"
    environment: str = "production"
    log_level: str = "INFO"
    allowed_origins: str = "*"  # comma-separated list; "*" allows all
    api_key: SecretStr | None = None
    rate_limit_chat_per_min: int = Field(default=20, ge=0)
    chat_timeout_sec: float = Field(default=75.0, gt=0)
    warmup_on_start: bool = True

    # -- database (Supabase session pooler, port 5432) -------------------------
    database_url: str = ""
    db_pool_min: int = Field(default=0, ge=0, le=5)
    db_pool_max: int = Field(default=3, ge=1, le=10)
    db_timeout_sec: float = Field(default=8.0, gt=0)
    db_statement_timeout_ms: int = Field(default=8000, ge=500)

    # -- M4 emotion classifier -------------------------------------------------
    emotion_model_dir: str = "emotion_model"
    emotion_threads: int = Field(default=2, ge=1, le=8)

    # -- embeddings / reranker -------------------------------------------------
    embeddings_enabled: bool = True
    embedding_model: str = "BAAI/bge-m3"
    embedding_max_seq_len: int = Field(default=256, ge=32, le=8192)
    embed_timeout_sec: float = Field(default=25.0, gt=0)
    torch_threads: int = Field(default=2, ge=1, le=8)
    rerank_enabled: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_candidates: int = Field(default=12, ge=2, le=50)
    rerank_top_n: int = Field(default=4, ge=1, le=20)

    # -- retrieval -------------------------------------------------------------
    vector_top_k: int = Field(default=20, ge=1, le=100)
    fts_top_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    top_verses: int = Field(default=4, ge=1, le=10)
    top_sermons: int = Field(default=3, ge=0, le=10)
    max_commentaries_per_verse: int = Field(default=4, ge=0, le=20)

    # -- LLM (Gemini 2.5 Flash by default, any OpenAI-compatible endpoint) -----
    llm_api_key: SecretStr | None = None
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = Field(default=0.55, ge=0.0, le=1.5)
    llm_max_tokens: int = Field(default=420, ge=60, le=2048)
    llm_timeout_sec: float = Field(default=40.0, gt=0)

    # -- conversation memory ---------------------------------------------------
    session_ttl_sec: int = Field(default=1800, ge=60)
    session_max_turns: int = Field(default=8, ge=2, le=40)
    session_max_count: int = Field(default=5000, ge=100)

    @field_validator("database_url")
    @classmethod
    def _normalize_dsn(cls, value: str) -> str:
        return value.strip().replace("postgresql+psycopg://", "postgresql://")

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def llm_enabled(self) -> bool:
        if not self.llm_model:
            return False
        if not self.llm_api_key:
            return False
        return bool(self.llm_api_key.get_secret_value().strip())

    @property
    def db_configured(self) -> bool:
        return bool(self.database_url)

    def public_dict(self) -> dict:
        """Safe summary for /healthz. Never contains the DSN or any secret."""
        return {
            "app": self.app_name,
            "version": self.version,
            "environment": self.environment,
            "embeddings_enabled": self.embeddings_enabled,
            "embedding_model": self.embedding_model,
            "rerank_enabled": self.rerank_enabled,
            "llm_model": self.llm_model if self.llm_enabled else None,
            "db_configured": self.db_configured,
            "rate_limit_chat_per_min": self.rate_limit_chat_per_min,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()

