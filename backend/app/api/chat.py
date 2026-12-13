"""POST /api/v1/chat/stream - SSE chat endpoint."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.dependencies import enforce_chat_rate_limit, get_services, require_api_key
from app.models import ChatRequest
from app.services.container import Services
from app.api.sse import SSE_HEADERS, with_heartbeat

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post(
    "/chat/stream",
    summary="Stream a grounded pastoral reply over SSE",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"text/event-stream": {}},
              "description": "SSE frames: status | text deltas | final metadata | error"},
        401: {"description": "Missing or wrong X-API-Key"},
        422: {"description": "Invalid request body"},
        429: {"description": "Rate limited"},
    },
)
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    services: Services = Depends(get_services),
    _: None = Depends(require_api_key),
    __: None = Depends(enforce_chat_rate_limit),
) -> StreamingResponse:
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex

    async def event_source():
        async for event in services.orchestrator.stream(payload, request_id=request_id):
            yield event

    return StreamingResponse(
        with_heartbeat(event_source()),
        media_type="text/event-stream",
        headers={"X-Request-ID": request_id, **SSE_HEADERS},
    )


__all__ = ["router"]
