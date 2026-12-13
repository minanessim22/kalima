"""Health/readiness endpoint used by HF Spaces and uptime checks."""
from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter, Depends, Query

from app.dependencies import get_services
from app.models import FeatureOut, HealthOut
from app.services.container import Services

router = APIRouter(tags=["system"])


@router.get("/healthz", response_model=HealthOut)
async def healthz(
    deep: bool = Query(default=False, description="Also ping the database"),
    services: Services = Depends(get_services),
) -> HealthOut:
    features = services.features()
    if deep and services.settings.db_configured:
        ok = await asyncio.to_thread(services.repository.ping)
        features["database"] = FeatureOut(
            name="database", status="ok" if ok else "error",
            detail={"configured": True, "checked": True, "ok": ok},
        )
    overall = "degraded" if any(
        feature.status in {"degraded", "error"} for feature in features.values()
    ) else "ok"
    return HealthOut(
        status=overall,
        version=services.settings.version,
        uptime_sec=round(time.monotonic() - services.started_at, 1),
        features=features,
        config=services.settings.public_dict(),
    )


__all__ = ["router"]
