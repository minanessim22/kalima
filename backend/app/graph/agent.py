"""The LangGraph empathy state machine.

    ClassifyState -> ProbeOrRetrieve -> StreamPastoralResponse

* ClassifyState runs the M4 emotion/crisis classifier (or heuristic fallback).
* ProbeOrRetrieve decides between a warm clarifying question (broad input),
  the safety path (crisis) and grounded retrieval (hybrid search + commentary
  join + sermon timestamps), then builds the LLM prompt. It never sends
  scripture text to the model.
* StreamPastoralResponse streams server-side text deltas through the custom
  LangGraph stream writer, substitutes placeholders with verbatim DB rows,
  appends the deterministic crisis addendum when needed, and emits the final
  `metadata` event.
"""
from __future__ import annotations

import logging
import time

from langgraph.config import get_stream_writer
from langgraph.graph import END, StateGraph

from emotions import CRISIS_ADDENDUM

from app.graph.state import AgentState
from app.models import (
    DetectedStateOut,
    MetaOut,
    MetadataEvent,
    SafetyOut,
    TimingsOut,
)
from app.services.placeholders import PlaceholderResolver, PlaceholderStream
from app.services.prompting import build_prompt, build_query_text, detect_off_topic
from app.services.retriever import RetrievalResult

log = logging.getLogger("app.graph")


def _writer():
    try:
        return get_stream_writer()
    except Exception:  # pragma: no cover - only outside a streaming context
        return lambda _payload: None


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 1)


async def classify_state(state: AgentState, *, services) -> dict:
    """Node 1: emotional/needs classification + crisis rules (M4)."""
    started = time.perf_counter()
    detected: DetectedStateOut = await services.emotions.classify(state["message"])
    timings = dict(state.get("timings") or {})
    timings["classify_ms"] = _ms(started)
    return {"state": detected, "timings": timings}


async def probe_or_retrieve(state: AgentState, *, services) -> dict:
    """Node 2: branch, retrieve grounded rows, build the prompt."""
    writer = _writer()
    started = time.perf_counter()
    settings = services.settings
    detected: DetectedStateOut = state["state"]
    message = state["message"]
    history = state.get("history") or []
    previous_mode = state.get("previous_mode")

    if detected.crisis.level != "none":
        decision = "crisis"
    elif detect_off_topic(message):
        decision = "offtopic"
    elif detected.is_broad and previous_mode != "probe":
        decision = "probe"
    else:
        decision = "retrieve"

    retrieval = RetrievalResult(verses=[], sermons=[], query="", degraded=False, reasons=[])
    degraded = False
    reasons: list[str] = []

    if decision == "retrieve":
        writer({"type": "status", "stage": "retrieving"})
        query_text = build_query_text(message, history)
        try:
            retrieval = await services.retriever.retrieve(
                query_text=query_text,
                emotions=[emotion.label for emotion in detected.emotions],
                needs=[need.label for need in detected.needs],
            )
            degraded = retrieval.degraded
            reasons = list(retrieval.reasons)
        except Exception as exc:  # noqa: BLE001 - degrade instead of dropping the reply
            log.exception("retrieval failed; answering without references")
            degraded = True
            reasons = [f"retrieval_failed:{type(exc).__name__}"]
            retrieval = RetrievalResult(verses=[], sermons=[], query=query_text, degraded=True,
                                        reasons=list(reasons))

    timings = dict(state.get("timings") or {})
    timings["retrieve_ms"] = _ms(started)
    prompt = build_prompt(
        decision=decision,  # type: ignore[arg-type]
        message=message,
        history=history,
        state=detected,
        verses=retrieval.verses,
        sermons=retrieval.sermons,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    return {
        "decision": decision,
        "retrieval": retrieval,
        "prompt": prompt,
        "timings": timings,
        "degraded": degraded,
        "degraded_reasons": reasons,
    }


def _timings_payload(timings: dict, total_ms: float, first_token_ms: float | None) -> TimingsOut:
    return TimingsOut(
        classify_ms=float(timings.get("classify_ms", 0.0) or 0.0),
        retrieve_ms=float(timings.get("retrieve_ms", 0.0) or 0.0),
        first_token_ms=first_token_ms,
        total_ms=round(float(total_ms), 1),
    )


def build_metadata(
    *,
    settings,
    state: AgentState,
    decision: str,
    detected: DetectedStateOut,
    retrieval: RetrievalResult,
    timings: dict,
    total_ms: float,
    first_token_ms: float | None,
    degraded: bool,
    reasons: list[str],
    dropped: list[str],
    addendum_applied: bool,
) -> dict:
    """Final `type: metadata` payload. Everything factual comes from DB rows."""
    safety = SafetyOut(
        crisis_level=detected.crisis.level,
        addendum_applied=addendum_applied,
        addendum=CRISIS_ADDENDUM if addendum_applied else None,
    )
    meta = MetaOut(
        request_id=state.get("request_id", ""),
        session_id=state.get("session_id", ""),
        model=settings.llm_model if settings.llm_enabled else None,
        emotion_source=detected.source,
        degraded=degraded,
        degraded_reasons=list(dict.fromkeys(reasons)),
        dropped_placeholders=list(dict.fromkeys(dropped)),
        timings=_timings_payload(timings, total_ms, first_token_ms),
    )
    event = MetadataEvent(
        decision=decision,  # type: ignore[arg-type]
        state=detected,
        verses=retrieval.verses if decision == "retrieve" else [],
        sermons=retrieval.sermons if decision == "retrieve" else [],
        safety=safety,
        meta=meta,
    )
    return event.model_dump(mode="json")


def _order_cited_first(retrieval: RetrievalResult, cited_verse_ids: set[str],
                       cited_sermon_ids: set[str]) -> RetrievalResult:
    """Stable-sort references so cited verses/sermons lead, and flag them ``cited``."""
    verses = [
        verse.model_copy(update={"cited": True}) if verse.id.upper() in cited_verse_ids else verse
        for verse in retrieval.verses
    ]
    sermons = [
        sermon.model_copy(update={"cited": True}) if str(sermon.chunk_id) in cited_sermon_ids else sermon
        for sermon in retrieval.sermons
    ]
    verses.sort(key=lambda verse: 0 if verse.id.upper() in cited_verse_ids else 1)
    sermons.sort(key=lambda sermon: 0 if str(sermon.chunk_id) in cited_sermon_ids else 1)
    return RetrievalResult(verses=verses, sermons=sermons, query=retrieval.query,
                           degraded=retrieval.degraded, reasons=list(retrieval.reasons))


async def stream_pastoral_response(state: AgentState, *, services) -> dict:
    """Node 3: stream the pastoral reply, resolve placeholders, emit metadata."""
    writer = _writer()
    started = time.perf_counter()
    settings = services.settings
    bundle = state["prompt"]
    decision = state["decision"]
    retrieval: RetrievalResult = state.get("retrieval") or RetrievalResult([], [], query="")
    timings = dict(state.get("timings") or {})
    degraded = bool(state.get("degraded"))
    reasons = list(state.get("degraded_reasons") or [])

    resolver = PlaceholderResolver.from_cards(retrieval.verses, retrieval.sermons)
    stream = PlaceholderStream(resolver)
    emitted: list[str] = []
    dropped: list[str] = []
    cited_verse_ids: set[str] = set()
    cited_sermon_ids: set[str] = set()
    first_token_ms: float | None = None

    def emit(piece: str) -> None:
        nonlocal first_token_ms
        if not piece:
            return
        if first_token_ms is None:
            first_token_ms = round((time.perf_counter() - started) * 1000.0, 1)
        emitted.append(piece)
        writer({"type": "text", "delta": piece})

    attempts = 0
    llm_failed = False
    while attempts < 2:
        attempts += 1
        try:
            async for delta in services.llm.stream(bundle):
                emit(stream.feed(delta))
            break
        except Exception as exc:  # noqa: BLE001 - retry once then fall back
            if attempts == 1 and not emitted:
                log.warning("LLM stream failed before any text (%s); retrying once", type(exc).__name__)
                continue
            log.exception("LLM stream failed; switching to deterministic fallback")
            llm_failed = True
            reasons.append(f"llm_failed:{type(exc).__name__}")
            degraded = True
            break

    if not emitted:
        fallback_stream = PlaceholderStream(resolver)
        try:
            async for delta in services.fallback_llm.stream(bundle):
                emit(fallback_stream.feed(delta))
            emit(fallback_stream.flush())
            dropped.extend(fallback_stream.dropped)
            cited_verse_ids |= fallback_stream.cited_verse_ids
            cited_sermon_ids |= fallback_stream.cited_sermon_ids
        except Exception:  # noqa: BLE001 - even the fallback must not crash the SSE stream
            log.exception("deterministic fallback failed")
        degraded = True
        reasons.append("deterministic_fallback")
    else:
        emit(stream.flush())
        dropped.extend(stream.dropped)
        cited_verse_ids |= stream.cited_verse_ids
        cited_sermon_ids |= stream.cited_sermon_ids
        if llm_failed:
            closing = "\nأنا هنا معاك، وأكمل معاك من غير استعجال."
            emit(closing)

    addendum_applied = decision == "crisis"
    # The deterministic crisis addendum goes ONLY in the red safety card (metadata),
    # never inside the regular assistant bubble; Android renders it once there.

    ordered_retrieval = _order_cited_first(retrieval, cited_verse_ids, cited_sermon_ids)

    total_ms = _ms(state.get("request_started", started))
    metadata = build_metadata(
        settings=settings,
        state=state,
        decision=decision,
        detected=state["state"],
        retrieval=ordered_retrieval,
        timings=timings,
        total_ms=total_ms,
        first_token_ms=first_token_ms,
        degraded=degraded,
        reasons=reasons,
        dropped=dropped,
        addendum_applied=addendum_applied,
    )
    writer(metadata)
    return {
        "emitted_text": "".join(emitted).strip(),
        "timings": timings,
        "degraded": degraded,
        "degraded_reasons": reasons,
    }


def build_agent_graph(services):
    async def classify_node(state: AgentState) -> dict:
        return await classify_state(state, services=services)

    async def retrieve_node(state: AgentState) -> dict:
        return await probe_or_retrieve(state, services=services)

    async def respond_node(state: AgentState) -> dict:
        return await stream_pastoral_response(state, services=services)

    graph = StateGraph(AgentState)
    graph.add_node("classify_state", classify_node)
    graph.add_node("probe_or_retrieve", retrieve_node)
    graph.add_node("stream_pastoral_response", respond_node)
    graph.set_entry_point("classify_state")
    graph.add_edge("classify_state", "probe_or_retrieve")
    graph.add_edge("probe_or_retrieve", "stream_pastoral_response")
    graph.add_edge("stream_pastoral_response", END)
    return graph.compile()


__all__ = ["build_agent_graph", "build_metadata", "classify_state", "probe_or_retrieve",
           "stream_pastoral_response"]
