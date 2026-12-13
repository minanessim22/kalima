"""LangGraph state for the empathy flow."""
from __future__ import annotations

from typing import TypedDict

from app.models import DetectedStateOut
from app.services.prompting import PromptBundle
from app.services.retriever import RetrievalResult


class AgentState(TypedDict, total=False):
    request_id: str
    session_id: str
    request_started: float
    message: str
    history: list[dict]
    previous_mode: str | None
    state: DetectedStateOut
    decision: str
    retrieval: RetrievalResult
    prompt: PromptBundle
    timings: dict[str, float]
    degraded: bool
    degraded_reasons: list[str]
    emitted_text: str
