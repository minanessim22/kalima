"""Chat orchestration: session memory + LangGraph custom streaming -> SSE events."""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator

from app.graph.agent import build_agent_graph
from app.graph.state import AgentState
from app.models import ChatRequest
from app.services.container import Services

log = logging.getLogger("app.orchestrator")

_ERROR_MESSAGE_AR = "حصلت مشكلة مؤقتة وأنا مش قادر أكمل الرد دلوقتي. جرّب تاني بعد لحظات، ولو الألم تقيل متسيبش نفسك لوحدك."


class ChatOrchestrator:
    def __init__(self, services: Services):
        self._services = services
        self._graph = build_agent_graph(services)

    async def stream(self, request: ChatRequest, *, request_id: str) -> AsyncIterator[dict]:
        services = self._services
        settings = services.settings
        session_id = request.session_id or uuid.uuid4().hex

        turns = await services.sessions.history(session_id)
        history = [{"role": turn.role, "text": turn.text} for turn in turns]
        previous_mode = next(
            (turn.mode for turn in reversed(turns) if turn.role == "assistant"), None
        )

        yield {"type": "status", "stage": "thinking", "session_id": session_id}
        await services.sessions.append(session_id, role="user", text=request.message)

        initial: AgentState = {
            "request_id": request_id,
            "session_id": session_id,
            "request_started": _monotonic(),
            "message": request.message,
            "history": history,
            "previous_mode": previous_mode,
            "timings": {},
        }
        emitted: list[str] = []
        metadata: dict | None = None

        try:
            async with asyncio.timeout(settings.chat_timeout_sec):
                async for event in self._graph.astream(initial, stream_mode="custom"):
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("type")
                    if kind == "text":
                        emitted.append(str(event.get("delta", "")))
                    elif kind == "metadata":
                        metadata = event
                    yield event
        except TimeoutError:
            log.warning("chat timed out rid=%s session=%s", request_id, session_id)
            yield {"type": "error", "code": "timeout", "retryable": True,
                   "message_ar": _ERROR_MESSAGE_AR}
        except Exception:  # noqa: BLE001 - never break the SSE contract with a stack trace
            log.exception("chat graph failed rid=%s session=%s", request_id, session_id)
            yield {"type": "error", "code": "internal_error", "retryable": True,
                   "message_ar": _ERROR_MESSAGE_AR}
        finally:
            text = "".join(emitted).strip()
            if text:
                try:
                    await services.sessions.append(
                        session_id, role="assistant", text=text,
                        mode=(metadata or {}).get("decision"),
                    )
                except Exception:  # noqa: BLE001 - memory persistence is best-effort
                    log.exception("failed to persist assistant turn session=%s", session_id)


def _monotonic() -> float:
    import time

    return time.perf_counter()


__all__ = ["ChatOrchestrator"]
