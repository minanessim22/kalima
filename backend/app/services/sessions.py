"""In-memory, TTL-bounded conversation memory.

Free-tier deployments have no Redis, so memory is process-local: it survives
requests but not a restart/redeploy. That is fine for short pastoral chats and
is documented in the README. The store keeps only the last few turns and never
writes user text to logs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass(slots=True)
class Turn:
    role: str
    text: str
    mode: str | None = None
    created_at: float = field(default_factory=time.monotonic)


@dataclass(slots=True)
class _Session:
    turns: list[Turn] = field(default_factory=list)
    updated_at: float = field(default_factory=time.monotonic)


class SessionStore:
    def __init__(self, *, ttl_sec: int = 1800, max_turns: int = 8, max_sessions: int = 5000):
        self._ttl = max(1, int(ttl_sec))
        self._max_turns = max(2, int(max_turns))
        self._max_sessions = max(1, int(max_sessions))
        self._sessions: dict[str, _Session] = {}

    def _prune(self, now: float) -> None:
        expired = [key for key, session in self._sessions.items()
                   if now - session.updated_at > self._ttl]
        for key in expired:
            self._sessions.pop(key, None)
        if len(self._sessions) > self._max_sessions:
            overflow = len(self._sessions) - self._max_sessions
            for key in list(self._sessions)[:overflow]:
                self._sessions.pop(key, None)

    async def history(self, session_id: str) -> list[Turn]:
        now = time.monotonic()
        self._prune(now)
        session = self._sessions.get(session_id)
        if session is None:
            return []
        session.updated_at = now
        return list(session.turns)

    async def last_assistant_mode(self, session_id: str) -> str | None:
        for turn in reversed(await self.history(session_id)):
            if turn.role == "assistant":
                return turn.mode
        return None

    async def append(self, session_id: str, *, role: str, text: str,
                     mode: str | None = None) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError(f"invalid role: {role!r}")
        now = time.monotonic()
        self._prune(now)
        session = self._sessions.setdefault(session_id, _Session())
        session.turns.append(Turn(role=role, text=text[:4000], mode=mode, created_at=now))
        if len(session.turns) > self._max_turns:
            del session.turns[: len(session.turns) - self._max_turns]
        session.updated_at = now

    async def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def stats(self) -> dict:
        return {"sessions": len(self._sessions), "ttl_sec": self._ttl,
                "max_turns": self._max_turns}


__all__ = ["SessionStore", "Turn"]
