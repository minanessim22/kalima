"""HF Model Repo provisioning for the M4 ONNX emotion artifacts."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from app.services.emotion_assets import EMOTION_REQUIRED_FILES, EmotionModelProvisioner

FILES = {
    "model_int8.onnx": b"fake-onnx-bytes",
    "tokenizer/tokenizer.json": b'{"version":"1.0"}',
    "thresholds.json": b'{"thresholds":{}}',
    "labels.json": b'{"emotions":[]}',
}


def _seed(directory) -> None:
    for relative, data in FILES.items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def test_existing_local_artifacts_skip_network(tmp_path):
    _seed(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no download expected when all artifacts are local")

    provisioner = EmotionModelProvisioner(tmp_path, "owner/kalima-emotion",
                                          transport=httpx.MockTransport(handler))
    assert provisioner.missing_files() == []
    assert asyncio.run(provisioner.ensure_available()) == []


def test_downloads_all_missing_artifacts_with_auth_and_skips_on_rerun(tmp_path, monkeypatch):
    requests: list[httpx.Request] = []
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        marker = "/resolve/v1/"
        assert marker in request.url.path
        relative = request.url.path.split(marker, 1)[1]
        return httpx.Response(200, content=FILES[relative])

    provisioner = EmotionModelProvisioner(
        tmp_path, "owner/kalima-emotion", token="hf_download_secret", revision="v1",
        transport=httpx.MockTransport(handler),
    )
    downloaded = asyncio.run(provisioner.ensure_available())

    assert downloaded == list(EMOTION_REQUIRED_FILES)
    assert len(requests) == len(FILES)
    assert all(r.method == "GET" for r in requests)
    assert all(r.headers.get("authorization") == "Bearer hf_download_secret" for r in requests)
    assert requests[0].url.host == "huggingface.co"
    assert requests[0].url.path == "/owner/kalima-emotion/resolve/v1/model_int8.onnx"
    for relative, data in FILES.items():
        assert (tmp_path / relative).read_bytes() == data
    assert list(tmp_path.rglob("*.part")) == []
    assert provisioner.missing_files() == []

    # A second call sees complete local files and does not even construct an HTTP client.
    def forbidden(request: httpx.Request) -> httpx.Response:
        raise AssertionError("must not download twice")

    rerun = EmotionModelProvisioner(tmp_path, "owner/kalima-emotion", transport=httpx.MockTransport(forbidden))
    assert asyncio.run(rerun.ensure_available()) == []


def test_missing_repo_id_reports_configuration_hint(tmp_path):
    provisioner = EmotionModelProvisioner(tmp_path, "", token=None)
    with pytest.raises(FileNotFoundError, match="HF_EMOTION_REPO_ID"):
        asyncio.run(provisioner.ensure_available())


def test_denied_download_raises_and_leaves_no_partial_file(tmp_path):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error": "Invalid credentials"})

    provisioner = EmotionModelProvisioner(
        tmp_path, "owner/private-emotion", token="hf_bad",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        asyncio.run(provisioner.ensure_available())
    assert len(requests) == 1
    assert list(tmp_path.rglob("*.part")) == []
    assert provisioner.missing_files() == list(EMOTION_REQUIRED_FILES)


def test_missing_file_in_repo_is_reported_clearly(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/model_int8.onnx"):
            return httpx.Response(200, content=b"onnx")
        return httpx.Response(404, json={"error": "Entry not found"})

    provisioner = EmotionModelProvisioner(
        tmp_path, "owner/kalima-emotion", transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError, match=r"tokenizer/tokenizer\.json"):
        asyncio.run(provisioner.ensure_available())
    assert (tmp_path / "model_int8.onnx").read_bytes() == b"onnx"
    assert not (tmp_path / "tokenizer" / "tokenizer.json").exists()
    assert list(tmp_path.rglob("*.part")) == []
    # The successful first download is reused on the next attempt.
    assert provisioner.missing_files() == [
        "tokenizer/tokenizer.json", "thresholds.json", "labels.json",
    ]
