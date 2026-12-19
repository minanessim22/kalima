"""LLM streaming adapters.

Gemini 2.5 Flash (free tier) is the default through its OpenAI-compatible
endpoint; switching to Qwen via OpenRouter / DashScope / a self-hosted Unsloth
server only changes LLM_BASE_URL + LLM_MODEL + LLM_API_KEY. The deterministic
responder keeps the product usable when no key is configured or the provider
fails: it is server-authored text plus placeholders resolved from the DB.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from typing import Protocol

from app.config import Settings
from app.services.prompting import PromptBundle

log = logging.getLogger("app.llm")


class LLMStreamer(Protocol):
    name: str

    def available(self) -> bool: ...

    def stream(self, bundle: PromptBundle) -> AsyncIterator[str]: ...


class OpenAICompatibleLLM:
    """Streaming chat-completions client (Gemini / Qwen / OpenAI-compatible)."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self.name = settings.llm_model
        self._client = None

    def available(self) -> bool:
        return self._settings.llm_enabled

    def _ensure_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self._settings.llm_api_key.get_secret_value(),
                base_url=self._settings.llm_base_url,
                timeout=self._settings.llm_timeout_sec,
                max_retries=0,
            )
        return self._client

    async def stream(self, bundle: PromptBundle) -> AsyncIterator[str]:
        client = self._ensure_client()
        stream = await client.chat.completions.create(
            model=self.name,
            messages=[
                {"role": "system", "content": bundle.system},
                {"role": "user", "content": bundle.user},
            ],
            temperature=bundle.temperature,
            max_tokens=bundle.max_tokens,
            stream=True,
            timeout=self._settings.llm_timeout_sec,
        )
        try:
            async for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                content = getattr(choices[0].delta, "content", None)
                if content:
                    yield content
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:  # noqa: BLE001 - closing must never mask the stream result
                    log.debug("failed to close LLM stream", exc_info=True)


def _chunks(text: str, size: int = 26) -> list[str]:
    return [text[index:index + size] for index in range(0, len(text), size)]


class DeterministicResponder:
    """Server-authored fallback (no LLM). Placeholders still resolve from the DB."""

    name = "deterministic"

    def available(self) -> bool:
        return True

    @staticmethod
    def _text(bundle: PromptBundle) -> str:
        verse = ""
        if bundle.verse_ids:
            verse = f" ويمكن الآية دي تلمسك: [[VERSE:{bundle.verse_ids[0]}]]"
        sermon = ""
        if bundle.sermon_ids:
            sermon = f" وفيه عظة ممكن تسمعها لما تكون مستعد: [[SERMON:{bundle.sermon_ids[0]}]]"
        feeling = bundle.emotion_label_ar
        feeling_part = f" إحساس {feeling}" if feeling else " اللي بتحس بيه"

        if bundle.mode == "probe":
            return (
                "أنا سامعك، واللي بتحس بيه مهم ومش صغير."
                + f" {feeling_part.strip()} لوحده يكفي إنك تحكي."
                + " ممكن تقولي أكتر: إيه أكتر حاجة تقيلة عليك دلوقتي؟"
            )
        if bundle.mode == "offtopic":
            return (
                "أنا هنا عشان أسندك في اللي على قلبك، مش متخصص في الكود أو الأخبار العامة."
                + " لو حابب تحكي عن اللي مضايقك أو مفرّحك أو شاغل بالك، أنا سامعك."
            )
        if bundle.mode == "crisis":
            return (
                "اللي بتحس بيه صعب جدًا، وأنا سامعك من غير أي حكم."
                + " أنت مش لوحدك في اللحظة دي، ومش مطلوب منك تتحمل ده لوحدك."
                + " خد نفس، وخلي حد قريب منك يكون معاك دلوقتي."
            )
        return (
            "أنا معاك في اللي بتحس بيه، ومش لازم تعدي منه لوحدك."
            + verse
            + sermon
            + " خد وقتك، وأنا هنا أسمعك وأكمل معاك خطوة بخطوة."
        )

    async def stream(self, bundle: PromptBundle) -> AsyncIterator[str]:
        for chunk in _chunks(self._text(bundle)):
            await asyncio.sleep(0)  # cooperatively yield between chunks
            yield chunk


def build_llm(settings: Settings) -> OpenAICompatibleLLM | DeterministicResponder:
    if settings.llm_enabled:
        log.info("LLM provider configured: %s", settings.llm_model)
        return OpenAICompatibleLLM(settings)
    log.warning("LLM_API_KEY is not set: deterministic responder will answer (no neural text)")
    return DeterministicResponder()


def pack_prompt_sections(bundle: PromptBundle) -> list[dict]:
    """Convenience for logging/tests; never logs message text."""
    return [
        {"role": "system", "length": len(bundle.system)},
        {"role": "user", "length": len(bundle.user)},
    ]


__all__ = [
    "DeterministicResponder",
    "LLMStreamer",
    "OpenAICompatibleLLM",
    "build_llm",
    "pack_prompt_sections",
]
