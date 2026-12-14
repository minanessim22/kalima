"""Provision the M4 emotion ONNX artifacts from a Hugging Face Model Repo.

The lightweight image does not need to bake the ~163 MB INT8 model or use Git LFS.
At startup (background warm-up) missing files are fetched from:

    https://huggingface.co/<HF_EMOTION_REPO_ID>/resolve/<revision>/<path>

Expected repo layout matches the NB2 output folder::

    model_int8.onnx
    tokenizer/tokenizer.json
    thresholds.json
    labels.json

A private repo can be used with HF_TOKEN. Downloads go to temporary `.part` files
and are atomically renamed, so an interrupted Colab/Render/Cloud Run cold start
never leaves a truncated artifact with a valid name.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from urllib.parse import quote

import httpx

log = logging.getLogger("app.emotion_assets")

HF_ENDPOINT = "https://huggingface.co"
EMOTION_REQUIRED_FILES: tuple[str, ...] = (
    "model_int8.onnx",
    "tokenizer/tokenizer.json",
    "thresholds.json",
    "labels.json",
)


class EmotionModelProvisioner:
    """Fetch missing emotion-model files into the configured model directory."""

    def __init__(
        self,
        model_dir: str | Path,
        repo_id: str = "",
        *,
        token: str | None = None,
        revision: str = "main",
        timeout_sec: float = 180.0,
        endpoint: str = HF_ENDPOINT,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.repo_id = (repo_id or "").strip().strip("/")
        self._token = (token or "").strip() or None
        self.revision = (revision or "main").strip() or "main"
        self.timeout_sec = float(timeout_sec)
        self._endpoint = endpoint.rstrip("/")
        self._transport = transport

    def missing_files(self) -> list[str]:
        missing: list[str] = []
        for relative in EMOTION_REQUIRED_FILES:
            path = self.model_dir / relative
            try:
                present = path.is_file() and path.stat().st_size > 0
            except OSError:
                present = False
            if not present:
                missing.append(relative)
        return missing

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/octet-stream"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _url(self, relative: str) -> str:
        repo = quote(self.repo_id, safe="/")
        revision = quote(self.revision, safe="/")
        path = quote(relative, safe="/")
        return f"{self._endpoint}/{repo}/resolve/{revision}/{path}"

    async def _download(self, client: httpx.AsyncClient, relative: str) -> None:
        destination = self.model_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".part")
        url = self._url(relative)
        try:
            async with client.stream("GET", url, headers=self._headers()) as response:
                if response.status_code in (401, 403):
                    raise RuntimeError(
                        f"HF Model Repo denied access to {relative!r} (HTTP {response.status_code}); "
                        "check HF_EMOTION_REPO_ID and HF_TOKEN access"
                    )
                if response.status_code == 404:
                    raise RuntimeError(
                        f"HF Model Repo {self.repo_id!r} has no file {relative!r} at revision {self.revision!r}"
                    )
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"HF Model Repo download failed for {relative!r} (HTTP {response.status_code})"
                    )
                size = 0
                with temporary.open("wb") as handle:
                    async for chunk in response.aiter_bytes(chunk_size=1 << 20):
                        if chunk:
                            handle.write(chunk)
                            size += len(chunk)
                if size == 0:
                    raise RuntimeError(f"HF Model Repo returned an empty file for {relative!r}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    async def ensure_available(self) -> list[str]:
        """Download missing artifacts; return the relative paths downloaded this call.

        If all required files already exist this is a fast no-network no-op.
        Raises FileNotFoundError when artifacts are missing and no repo is configured,
        or RuntimeError when the Hub download fails.
        """
        missing = self.missing_files()
        if not missing:
            return []
        if not self.repo_id:
            raise FileNotFoundError(
                f"emotion model artifacts missing ({missing}); place them in {self.model_dir} "
                "or set HF_EMOTION_REPO_ID to a Hugging Face Model Repo containing them"
            )
        timeout = httpx.Timeout(self.timeout_sec, connect=15.0)
        log.info("downloading %d emotion-model file(s) from HF repo %s", len(missing), self.repo_id)
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            for relative in missing:
                await self._download(client, relative)
                log.info("emotion-model artifact ready: %s", relative)
        return missing


__all__ = ["EMOTION_REQUIRED_FILES", "EmotionModelProvisioner", "HF_ENDPOINT"]
