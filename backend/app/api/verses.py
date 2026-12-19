"""Bible reader endpoints: one verse + all deterministic father commentaries."""
from __future__ import annotations

import asyncio
import re

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_services, require_api_key
from app.models import CommentaryOut, VerseOut
from app.services.container import Services
from app.services.repository import RepositoryError, RepositoryUnavailable
from app.services.retriever import verse_from_row

router = APIRouter(prefix="/api/v1", tags=["bible"])

_VERSE_ID = re.compile(r"^[A-Z0-9]{3}-[0-9]{1,3}-[0-9]{1,3}$")
_MAX_COMMENTARIES = 10


def _service_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={"code": "database_unavailable", "message_ar": "قاعدة البيانات مش متاحة دلوقتي، جرّب بعد لحظات."},
    )


@router.get("/verses/{verse_id}", response_model=VerseOut)
async def get_verse(
    verse_id: str,
    services: Services = Depends(get_services),
    _: None = Depends(require_api_key),
) -> VerseOut:
    normalized = verse_id.strip().upper()
    if not _VERSE_ID.match(normalized):
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_verse_id", "message_ar": "صيغة الآية غلط. المثال الصحيح: MAT-11-28."},
        )
    try:
        row = await asyncio.to_thread(services.repository.get_verse, normalized)
        commentary_rows = await asyncio.to_thread(
            services.repository.fetch_commentaries, [normalized])
    except (RepositoryUnavailable, RepositoryError):
        raise _service_unavailable() from None
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "verse_not_found", "message_ar": "الآية دي مش موجودة في قاعدة البيانات."},
        )
    commentaries: list[CommentaryOut] = []
    for item in commentary_rows[:_MAX_COMMENTARIES]:
        content = " ".join(str(item.get("content") or "").split())
        if not content:
            continue
        commentaries.append(CommentaryOut(
            father=str(item.get("father") or "غير معروف"),
            source_book=item.get("source_book"),
            content=content[:1500],
            source_url=item.get("source_url"),
        ))
    return verse_from_row(row).model_copy(update={"commentaries": commentaries})


__all__ = ["router"]
