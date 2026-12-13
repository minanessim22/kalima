"""SSE encoding and heartbeat handling."""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def encode_event(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, separators=(',', ':'))}\n\n"


async def with_heartbeat(source: AsyncIterator[dict], *, interval: float = 15.0) -> AsyncIterator[str]:
    """Encode events and keep the connection warm with SSE comments while waiting."""
    agen = source.__aiter__()
    pending = asyncio.ensure_future(agen.__anext__())
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if not done:
                yield ": ping\n\n"
                continue
            try:
                event = pending.result()
            except StopAsyncIteration:
                break
            yield encode_event(event)
            pending = asyncio.ensure_future(agen.__anext__())
    finally:
        if not pending.done():
            pending.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await pending
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await agen.aclose()


__all__ = ["SSE_HEADERS", "encode_event", "with_heartbeat"]
