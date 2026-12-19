"""Runtime configuration. Every knob is an environment variable (or .env entry)."""
from __future__ import annotations

import logging
from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"
DEFAULT_EMBEDDING_MODEL = "jina-embeddings-v3"
DEFAULT_EMBEDDING_DIM = 1024
DEFAULT_EMBEDDING_TASK = "retrieval.query"
log = logging.getLogger(__name__)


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
    emotion_threads: int = Field(default=1, ge=1, le=8)
    hf_emotion_repo_id: str = ""
    hf_emotion_revision: str = "main"
    hf_emotion_timeout_sec: float = Field(default=180.0, gt=0, le=900)
    hf_token: SecretStr | None = None  # optional: read access for a private emotion Model Repo

    # -- remote query embeddings (Jina AI; separate key from the chat LLM) -----
    embeddings_enabled: bool = True
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimensions: int = Field(default=DEFAULT_EMBEDDING_DIM, ge=1, le=3072)
    jina_api_key: SecretStr | None = None
    jina_api_url: str = DEFAULT_JINA_EMBEDDINGS_URL
    embed_timeout_sec: float = Field(default=8.0, gt=0, le=60)
    embed_cooldown_sec: float = Field(default=30.0, ge=0, le=3600)

    # -- remote Jina reranker (no local cross-encoder / torch) -----------------
    rerank_enabled: bool = True
    rerank_model: str = "jina-reranker-v2-base-multilingual"
    rerank_url: str = "https://api.jina.ai/v1/rerank"
    rerank_timeout_sec: float = Field(default=6.0, gt=0, le=60)
    rerank_top_k: int = Field(default=20, ge=1, le=50)

    # -- retrieval -------------------------------------------------------------
    vector_top_k: int = Field(default=20, ge=1, le=100)
    fts_top_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    top_verses: int = Field(default=4, ge=1, le=10)
    top_sermons: int = Field(default=3, ge=0, le=10)
    max_commentaries_per_verse: int = Field(default=4, ge=0, le=20)

    # -- LLM (Gemini 3.1 Flash-Lite by default, any OpenAI-compatible endpoint) -
    llm_api_key: SecretStr | None = None
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-3.1-flash-lite"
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

    @field_validator("embedding_model", mode="before")
    @classmethod
    def _require_jina_embedding_model(cls, value):
        # Existing Render/Cloud Run env files may still say BAAI/bge-m3 or
        # gemini-embedding-001. Ignore those stale overrides: all stored vectors
        # must come from the Jina model this backend now queries.
        requested = str(value or "").strip()
        if requested and requested != DEFAULT_EMBEDDING_MODEL:
            log.warning("Ignoring EMBEDDING_MODEL=%r; this schema requires %s (1024-d)",
                        requested, DEFAULT_EMBEDDING_MODEL)
        return DEFAULT_EMBEDDING_MODEL

    @field_validator("embedding_dimensions", mode="before")
    @classmethod
    def _require_embedding_dimension(cls, value):
        if value not in (None, "") and str(value).strip() != str(DEFAULT_EMBEDDING_DIM):
            log.warning("Ignoring EMBEDDING_DIMENSIONS=%r; halfvec(1024) requires %d",
                        value, DEFAULT_EMBEDDING_DIM)
        return DEFAULT_EMBEDDING_DIM

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def llm_enabled(self) -> bool:
        if not self.llm_model:
            return False
        return self.llm_api_key_value is not None

    @property
    def jina_api_key_value(self) -> str | None:
        """Plain Jina key for the Authorization header only; never expose publicly."""
        if not self.jina_api_key:
            return None
        value = self.jina_api_key.get_secret_value().strip()
        return value or None

    @property
    def llm_api_key_value(self) -> str | None:
        """Plain Gemini key for request headers only; never include in public_dict."""
        if not self.llm_api_key:
            return None
        value = self.llm_api_key.get_secret_value().strip()
        return value or None

    @property
    def db_configured(self) -> bool:
        return bool(self.database_url)

    @property
    def hf_token_value(self) -> str | None:
        """Plain HF token for request headers only; never include in public_dict."""
        if not self.hf_token:
            return None
        value = self.hf_token.get_secret_value().strip()
        return value or None

    def public_dict(self) -> dict:
        """Safe summary for /healthz. Never contains the DSN or any secret."""
        return {
            "app": self.app_name,
            "version": self.version,
            "environment": self.environment,
            "embeddings_enabled": self.embeddings_enabled,
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "embedding_task": DEFAULT_EMBEDDING_TASK,
            "jina_api_url": self.jina_api_url or DEFAULT_JINA_EMBEDDINGS_URL,
            "jina_api_key_configured": self.jina_api_key_value is not None,
            "hf_token_configured": self.hf_token_value is not None,
            "hf_emotion_repo_id": self.hf_emotion_repo_id or None,
            "emotion_model_dir": self.emotion_model_dir,
            "rerank_enabled": self.rerank_enabled,
            "rerank_model": self.rerank_model,
            "rerank_url": self.rerank_url,
            "rerank_top_k": self.rerank_top_k,
            "llm_model": self.llm_model if self.llm_enabled else None,
            "db_configured": self.db_configured,
            "rate_limit_chat_per_min": self.rate_limit_chat_per_min,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
