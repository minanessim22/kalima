"""Sermon browser endpoint (mood/topic filters backed by M3 chunk tags)."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query, status

from emotions import EMOTIONS

from app.dependencies import get_services, require_api_key
from app.models import SermonListItemOut
from app.services.container import Services
from app.services.repository import RepositoryError, RepositoryUnavailable
from app.services.youtube import youtube_url

router = APIRouter(prefix="/api/v1", tags=["sermons"])


@router.get("/sermons", response_model=list[SermonListItemOut])
async def list_sermons(
    limit: int = Query(default=20, ge=1, le=100),
    emotion: str | None = Query(default=None, description="One of the M3 emotion tags"),
    topic: str | None = Query(default=None, description="One of the M3 topic tags"),
    services: Services = Depends(get_services),
    _: None = Depends(require_api_key),
) -> list[SermonListItemOut]:
    if emotion is not None and emotion not in EMOTIONS:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_emotion", "message_ar": f"التاج مش معروف. القيم المتاحة: {', '.join(EMOTIONS)}"},
        )
    try:
        rows = await asyncio.to_thread(
            services.repository.list_sermons, limit, emotion=emotion, topic=topic)
    except (RepositoryUnavailable, RepositoryError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "database_unavailable", "message_ar": "قاعدة البيانات مش متاحة دلوقتي، جرّب بعد لحظات."},
        ) from None
    return [
        SermonListItemOut(
            id=int(row["id"]),
            title=str(row.get("title") or ""),
            speaker=row.get("speaker"),
            audio_url=(str(row.get("audio_url") or "").strip() or None),
            duration_sec=int(row.get("duration_sec") or 0),
            source_url=row.get("source_url"),
            youtube_url=youtube_url(row.get("source_url") or row.get("youtube_id")),
        )
        for row in rows
    ]


__all__ = ["router"]
