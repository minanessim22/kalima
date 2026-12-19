"""Pydantic models shared by the API, graph and retrieval layers."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64,
                                   pattern=r"^[A-Za-z0-9_\-]{1,64}$")

    @field_validator("message")
    @classmethod
    def _clean_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message is empty")
        return cleaned


class EmotionScoreOut(BaseModel):
    label: str
    prob: float = Field(ge=0.0, le=1.0)


class CrisisHitOut(BaseModel):
    phrase: str
    level: Literal["elevated", "critical"]


class CrisisInfoOut(BaseModel):
    level: Literal["none", "elevated", "critical"] = "none"
    hits: list[CrisisHitOut] = Field(default_factory=list)


class DetectedStateOut(BaseModel):
    emotions: list[EmotionScoreOut] = Field(default_factory=list)
    needs: list[EmotionScoreOut] = Field(default_factory=list)
    primary_emotion: str | None = None
    crisis: CrisisInfoOut = Field(default_factory=CrisisInfoOut)
    is_broad: bool = False
    source: Literal["model", "heuristic"] = "heuristic"


class CommentaryOut(BaseModel):
    father: str
    source_book: str | None = None
    content: str
    source_url: str | None = None


class VerseOut(BaseModel):
    id: str
    book_code: str
    book_name_ar: str
    chapter: int
    verse_num: int
    text_diacritized: str
    score: float | None = None
    cited: bool = False
    commentaries: list[CommentaryOut] = Field(default_factory=list)


class SermonOut(BaseModel):
    chunk_id: int
    sermon_id: int
    title: str
    speaker: str | None = None
    audio_url: str | None = None
    start_sec: float
    end_sec: float
    transcript_excerpt: str
    emotion_tags: list[str] = Field(default_factory=list)
    topic_tags: list[str] = Field(default_factory=list)
    score: float | None = None
    cited: bool = False
    youtube_url: str | None = None


class SermonListItemOut(BaseModel):
    id: int
    title: str
    speaker: str | None = None
    audio_url: str | None = None
    duration_sec: int
    source_url: str | None = None
    youtube_url: str | None = None


class SafetyOut(BaseModel):
    crisis_level: Literal["none", "elevated", "critical"] = "none"
    addendum_applied: bool = False
    addendum: str | None = None


class TimingsOut(BaseModel):
    classify_ms: float = 0.0
    retrieve_ms: float = 0.0
    first_token_ms: float | None = None
    total_ms: float = 0.0


class MetaOut(BaseModel):
    request_id: str
    session_id: str
    model: str | None = None
    emotion_source: str = "heuristic"
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
    dropped_placeholders: list[str] = Field(default_factory=list)
    timings: TimingsOut = Field(default_factory=TimingsOut)


class MetadataEvent(BaseModel):
    type: Literal["metadata"] = "metadata"
    decision: Literal["probe", "retrieve", "crisis", "offtopic"]
    state: DetectedStateOut
    verses: list[VerseOut] = Field(default_factory=list)
    sermons: list[SermonOut] = Field(default_factory=list)
    safety: SafetyOut = Field(default_factory=SafetyOut)
    meta: MetaOut


class FeatureOut(BaseModel):
    name: str
    status: Literal["ok", "degraded", "disabled", "error"]
    detail: dict = Field(default_factory=dict)


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    version: str
    uptime_sec: float
    features: dict[str, FeatureOut]
    config: dict


class ErrorOut(BaseModel):
    code: str
    message_ar: str
    retryable: bool = False
