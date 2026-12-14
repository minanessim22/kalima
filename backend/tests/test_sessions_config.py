"""Session store and settings tests."""
from __future__ import annotations

import asyncio

import pytest

from app.config import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_API_BASE_URL,
    Settings,
)
from app.dependencies import RateLimiter
from app.services.sessions import SessionStore


def test_session_store_caps_turns_and_tracks_modes():
    store = SessionStore(ttl_sec=60, max_turns=2, max_sessions=10)

    async def scenario():
        await store.append("s", role="user", text="a")
        await store.append("s", role="user", text="b")
        await store.append("s", role="user", text="c")
        history = await store.history("s")
        assert [turn.text for turn in history] == ["b", "c"]
        await store.append("s", role="assistant", text="d", mode="probe")
        assert await store.last_assistant_mode("s") == "probe"
        await store.clear("s")
        assert await store.history("s") == []

    asyncio.run(scenario())


def test_session_store_rejects_unknown_roles():
    store = SessionStore()
    with pytest.raises(ValueError):
        asyncio.run(store.append("s", role="system", text="x"))


def test_settings_normalizes_dsn_and_hides_secrets():
    settings = Settings(
        database_url="postgresql+psycopg://user:pass@host:5432/db",
        allowed_origins="https://a.example, https://b.example",
        llm_api_key="super-secret",
        api_key="client-key",
        hf_token="hf_super_secret",
        llm_model="gemini-3.1-flash-lite",
    )
    assert settings.database_url == "postgresql://user:pass@host:5432/db"
    assert settings.cors_origins == ["https://a.example", "https://b.example"]
    assert settings.llm_enabled is True
    public = str(settings.public_dict())
    assert "super-secret" not in public
    assert "client-key" not in public
    assert "hf_super_secret" not in public
    assert "postgresql://" not in public
    assert settings.hf_token_value == "hf_super_secret"
    assert settings.public_dict()["hf_token_configured"] is True


def test_settings_without_llm_key_reports_disabled():
    settings = Settings(_env_file=None, llm_api_key=None)
    assert settings.llm_enabled is False
    assert settings.public_dict()["llm_model"] is None
    assert settings.llm_model == "gemini-3.1-flash-lite"


def test_lightweight_gemini_embedding_defaults():
    settings = Settings(_env_file=None)
    assert settings.llm_model == "gemini-3.1-flash-lite"
    assert settings.gemini_api_base_url == DEFAULT_GEMINI_API_BASE_URL
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL == "gemini-embedding-001"
    assert settings.embedding_dimensions == DEFAULT_EMBEDDING_DIM == 1024
    assert settings.public_dict()["embedding_model"] == "gemini-embedding-001"
    assert settings.public_dict()["embedding_dimensions"] == 1024
    assert settings.embed_timeout_sec <= 10.0
    assert settings.public_dict()["hf_token_configured"] is False
    assert settings.hf_token_value is None


def test_rate_limiter_sliding_window():
    limiter = RateLimiter(2)

    async def scenario():
        assert await limiter.allow("ip") is True
        assert await limiter.allow("ip") is True
        assert await limiter.allow("ip") is False
        assert await limiter.allow("other-ip") is True

    asyncio.run(scenario())
