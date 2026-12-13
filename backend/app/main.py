"""FastAPI application factory for the Rafiq pastoral API (M5).

    uvicorn app.main:app --host 0.0.0.0 --port 7860

The factory accepts explicit `Settings`/`Services` so tests can inject fakes and
never touch Postgres, Hugging Face, or an LLM provider.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import chat, health, sermons, verses
from app.config import Settings, get_settings
from app.dependencies import RateLimiter
from app.services.container import Services, build_services

log = logging.getLogger("app.main")
_logging_configured = False

_UNEXPECTED_ERROR_AR = "حصلت مشكلة غير متوقعة وأنا مش قادر أكمل دلوقتي. جرّب تاني بعد لحظات."


def configure_logging(level: str) -> None:
    global _logging_configured
    if _logging_configured:
        return
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _logging_configured = True


def create_app(settings: Settings | None = None,
               services: Services | None = None) -> FastAPI:
    if settings is None:
        settings = services.settings if services is not None else get_settings()
    if services is None:
        services = build_services(settings)
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        warmup_task: asyncio.Task | None = None
        if settings.warmup_on_start:
            warmup_task = asyncio.create_task(services.warmup(), name="rafiq-warmup")
        try:
            yield
        finally:
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await warmup_task
            await services.aclose()

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "Empathy-first pastoral companion API: Egyptian-Arabic emotion classification, "
            "crisis guardrail, hybrid scripture/sermon retrieval, and strict zero-hallucination "
            "grounding. Text is streamed as SSE; the final `metadata` event carries the "
            "verbatim verses, attributed commentaries and timestamped sermons."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.services = services
    app.state.rate_limiter = RateLimiter(settings.rate_limit_chat_per_min)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
            allow_credentials=False,
            expose_headers=["X-Request-ID"],
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.headers["X-Request-ID"] = request_id
        if request.url.path != "/healthz":
            log.info("%s %s -> %d (%.0f ms) rid=%s",
                     request.method, request.url.path, response.status_code, elapsed_ms, request_id)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError):
        # Never echo the submitted message text back in the error payload.
        details = [
            {"loc": list(error.get("loc", [])), "type": error.get("type")}
            for error in exc.errors()[:5]
        ]
        return JSONResponse(status_code=422, content={
            "code": "invalid_request",
            "message_ar": "الطلب مش مظبوط: الرسالة لازم تكون نص غير فاضي وأقل من ٢٠٠٠ حرف.",
            "retryable": False,
            "details": details,
        })

    @app.exception_handler(Exception)
    async def unhandled_error(_request: Request, exc: Exception):
        log.exception("unhandled exception: %s", type(exc).__name__, exc_info=exc)
        return JSONResponse(status_code=500, content={
            "code": "internal_error",
            "message_ar": _UNEXPECTED_ERROR_AR,
            "retryable": True,
        })

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {
            "service": settings.app_name,
            "version": settings.version,
            "docs": "/docs",
            "health": "/healthz",
            "chat_stream": "POST /api/v1/chat/stream",
            "verse": "GET /api/v1/verses/{verse_id}",
            "sermons": "GET /api/v1/sermons",
        }

    @app.get("/health", include_in_schema=False)
    async def health_alias() -> dict:
        return {"status": services.health_status(), "health": "/healthz"}

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(verses.router)
    app.include_router(sermons.router)
    return app


app = create_app()
