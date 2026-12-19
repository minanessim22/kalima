"""Service container + production factory.

`Services` is the single dependency-injection point: production builds it from
`Settings`, tests build it with fakes and pass it to `create_app(settings, services)`.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.config import Settings
from app.models import FeatureOut
from app.services.embedder import Embedder
from app.services.emotion_assets import EmotionModelProvisioner
from app.services.emotions import EmotionService, classifier_factory
from app.services.llm import DeterministicResponder, LLMStreamer, build_llm
from app.services.repository import Repository
from app.services.reranker import Reranker, build_reranker
from app.services.retriever import RetrievalService
from app.services.sessions import SessionStore

if TYPE_CHECKING:  # pragma: no cover - import cycle only for type checkers
    from app.orchestrator import ChatOrchestrator

log = logging.getLogger("app.services")


@dataclass
class Services:
    settings: Settings
    emotions: EmotionService
    retriever: RetrievalService
    llm: LLMStreamer
    fallback_llm: DeterministicResponder
    sessions: SessionStore
    repository: Repository
    embedder: Embedder
    reranker: Reranker
    started_at: float = field(default_factory=time.monotonic)
    _orchestrator: "ChatOrchestrator | None" = field(default=None, repr=False)

    @property
    def orchestrator(self) -> "ChatOrchestrator":
        if self._orchestrator is None:
            from app.orchestrator import ChatOrchestrator

            self._orchestrator = ChatOrchestrator(self)
        return self._orchestrator

    async def warmup(self) -> None:
        await self.emotions.warmup()
        await self.embedder.warmup()

    async def aclose(self) -> None:
        try:
            await self.embedder.aclose()
        finally:
            self.repository.close()
            reranker_close = getattr(self.reranker, "aclose", None)
            if reranker_close is not None:
                await reranker_close()

    def features(self) -> dict[str, FeatureOut]:
        emotion = self.emotions.status()
        embedder = self.embedder.status()
        reranker = self.reranker.status()
        deterministic_llm = isinstance(self.llm, DeterministicResponder) or getattr(self.llm, "name", "") == "deterministic"
        embedder_state = embedder.get("state")
        embedder_status = {"ready": "ok", "disabled": "disabled", "error": "error"}.get(
            embedder_state, "degraded")
        return {
            "emotion": FeatureOut(
                name="emotion_classifier",
                status="ok" if emotion.get("loaded") else "degraded",
                detail=emotion,
            ),
            "embeddings": FeatureOut(name="embeddings", status=embedder_status, detail=embedder),
            "reranker": FeatureOut(
                name="reranker",
                status="ok" if reranker.get("state") == "ok" else "disabled",
                detail=reranker,
            ),
            "llm": FeatureOut(
                name="llm",
                status="degraded" if deterministic_llm else "ok",
                detail={"model": getattr(self.llm, "name", None), "deterministic": deterministic_llm},
            ),
            "database": FeatureOut(
                name="database",
                status="ok" if self.settings.db_configured else "degraded",
                detail={"configured": self.settings.db_configured},
            ),
        }

    def health_status(self) -> str:
        return "degraded" if any(
            feature.status in {"degraded", "error"} for feature in self.features().values()
        ) else "ok"


def build_services(settings: Settings) -> Services:
    """Wire production services. No network or model I/O happens here."""
    repository = Repository(settings)
    embedder = Embedder(settings)
    reranker = build_reranker(settings)
    provisioner = EmotionModelProvisioner(
        settings.emotion_model_dir,
        settings.hf_emotion_repo_id,
        token=settings.hf_token_value,
        revision=settings.hf_emotion_revision,
        timeout_sec=settings.hf_emotion_timeout_sec,
    )
    retriever = RetrievalService(repository, embedder, reranker, settings)
    sessions = SessionStore(
        ttl_sec=settings.session_ttl_sec,
        max_turns=settings.session_max_turns,
        max_sessions=settings.session_max_count,
    )
    return Services(
        settings=settings,
        emotions=EmotionService(
            classifier_factory(settings.emotion_model_dir, threads=settings.emotion_threads),
            asset_loader=provisioner.ensure_available,
        ),
        retriever=retriever,
        llm=build_llm(settings),
        fallback_llm=DeterministicResponder(),
        sessions=sessions,
        repository=repository,
        embedder=embedder,
        reranker=reranker,
    )


__all__ = ["Services", "build_services"]
