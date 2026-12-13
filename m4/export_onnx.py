"""Export the fine-tuned MARBERTv2 emotion model to ONNX INT8 and verify it.

Steps (all CPU, ~2-4 minutes for the 163M-param MARBERTv2):
    1. rebuild the model from ``best_model.pt`` (written by train_emotion.py)
    2. torch.onnx.export with fixed sequence length 128 and dynamic batch axis
    3. onnx.checker + fp32 parity (torch vs onnxruntime)
    4. dynamic INT8 quantization (MatMul weights) -> ~4x smaller, ~3x faster on CPU
    5. INT8 parity + latency benchmark, then a manifest.json

The output directory IS the runtime model directory consumed by
``emotions.EmotionClassifier``; it must stay next to the tokenizer/ and
thresholds.json written by training.

Usage:
    python export_onnx.py --model-path /content/.../best_model.pt \
                          --out /content/drive/MyDrive/kalima/work/emotion_m4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import onnx
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel
except ImportError as e:  # pragma: no cover - environment guard
    raise SystemExit(
        "export_onnx.py needs torch, transformers, onnx, onnxruntime:\n"
        "  pip install -q torch transformers onnx onnxruntime"
    ) from e

from emotions import EMOTIONS, NEEDS, Thresholds
from train_emotion import EmotionModel

log = logging.getLogger("export_onnx")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_model(model_path: Path) -> tuple[EmotionModel, dict]:
    if not model_path.exists():
        raise FileNotFoundError(f"missing {model_path} (train_emotion.py writes it to --local-ckpt)")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    for key in ("base", "heads", "base_name", "max_len"):
        if key not in ckpt:
            raise ValueError(f"{model_path} is not a train_emotion.py checkpoint (missing {key!r})")
    # Eager attention traces to explicit MatMul/Softmax ops (portable across ONNX runtimes);
    # the sdpa path emits tracer warnings about Python booleans in the mask.
    try:
        base = AutoModel.from_pretrained(ckpt["base_name"], attn_implementation="eager")
    except TypeError:  # pragma: no cover - transformers < 4.36
        base = AutoModel.from_pretrained(ckpt["base_name"])
    model = EmotionModel(base, base.config.hidden_size)
    merged = {f"base.{k}": v for k, v in ckpt["base"].items()}
    merged |= {f"heads.{k}": v for k, v in ckpt["heads"].items()}
    model.load_state_dict(merged, strict=True)
    model.eval()
    return model, ckpt


def _export_fp32(model: EmotionModel, ckpt: dict, path: Path, opset: int, max_len: int) -> None:
    vocab = int(model.base.config.vocab_size)
    g = torch.Generator().manual_seed(0)
    dummy_ids = torch.randint(1, vocab, (2, max_len), generator=g, dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids)
    kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=["emotion_logits", "need_logits"],
        dynamic_axes={
            "input_ids": {0: "batch"},
            "attention_mask": {0: "batch"},
            "emotion_logits": {0: "batch"},
            "need_logits": {0: "batch"},
        },
    )
    try:  # torch >= 2.6 defaults to the dynamo exporter; force the stable TorchScript path
        torch.onnx.export(model, (dummy_ids, dummy_mask), str(path), dynamo=False, **kwargs)
    except TypeError:  # pragma: no cover - older torch without `dynamo`
        torch.onnx.export(model, (dummy_ids, dummy_mask), str(path), **kwargs)
    onnx.checker.check_model(str(path))
    log.info("exported fp32 ONNX: %s (%.1f MB)", path.name, path.stat().st_size / 1e6)


def _run_ort(path: Path, input_ids: np.ndarray, attention_mask: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray]:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outputs = sess.run(["emotion_logits", "need_logits"],
                       {"input_ids": input_ids, "attention_mask": attention_mask})
    return outputs[0], outputs[1]


def _max_abs_diff(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    return float(max(np.max(np.abs(a[0] - b[0])), np.max(np.abs(a[1] - b[1]))))


def _parity_check(model: EmotionModel, onnx_path: Path, max_len: int, name: str) -> float:
    vocab = int(model.base.config.vocab_size)
    g = np.random.default_rng(7)
    ids = g.integers(1, vocab, size=(8, max_len), dtype=np.int64)
    mask = np.ones_like(ids)
    # A few truncated/padded rows make the check less synthetic.
    mask[1, -32:] = 0
    mask[2, -96:] = 0
    with torch.no_grad():
        torch_out = model(torch.from_numpy(ids), torch.from_numpy(mask))
    torch_np = (torch_out[0].numpy(), torch_out[1].numpy())
    onnx_np = _run_ort(onnx_path, ids, mask)
    diff = _max_abs_diff(torch_np, onnx_np)
    log.info("%s parity: max |logit diff| = %.5f", name, diff)
    return diff


def _benchmark(onnx_path: Path, max_len: int, runs: int = 30) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"],
                                sess_options=ort.SessionOptions())
    ids = np.ones((1, max_len), dtype=np.int64)
    mask = np.ones((1, max_len), dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": mask}
    for _ in range(3):
        sess.run(None, feed)
    latencies: list[float] = []
    for _ in range(max(1, runs)):
        started = time.perf_counter()
        sess.run(None, feed)
        latencies.append((time.perf_counter() - started) * 1000.0)
    latencies.sort()
    return {
        "runs": len(latencies),
        "p50_ms": round(latencies[len(latencies) // 2], 1),
        "mean_ms": round(sum(latencies) / len(latencies), 1),
        "p95_ms": round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 1),
    }


def export(model_path: str | Path, out_dir: str | Path, *, opset: int = 17,
           quantize: bool = True, keep_fp32: bool = False,
           max_len: int | None = None) -> dict:
    """Export + quantize + verify. Returns the manifest that is also written to disk."""
    model_path = Path(model_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_json = out_dir / "tokenizer" / "tokenizer.json"
    thresholds_path = out_dir / "thresholds.json"
    labels_path = out_dir / "labels.json"
    for required in (tokenizer_json, thresholds_path, labels_path):
        if not required.exists():
            raise FileNotFoundError(
                f"missing {required}; run train_emotion.py with --out {out_dir} first"
            )
    thresholds = Thresholds.load(thresholds_path)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    if labels.get("emotions") != list(EMOTIONS) or labels.get("needs") != list(NEEDS):
        raise ValueError("labels.json does not match the runtime label order in emotions.py")

    model, ckpt = _load_model(model_path)
    seq_len = int(max_len or ckpt["max_len"])
    if seq_len != thresholds.max_len:
        log.warning("sequence length %d != thresholds.max_len %d", seq_len, thresholds.max_len)

    local_tmp = Path(tempfile.mkdtemp(prefix="rafiq_onnx_"))
    fp32_path = (out_dir / "model_fp32.onnx") if keep_fp32 else (local_tmp / "model_fp32.onnx")
    int8_path = out_dir / "model_int8.onnx"

    _export_fp32(model, ckpt, fp32_path, opset, seq_len)
    fp32_diff = _parity_check(model, fp32_path, seq_len, "fp32")

    manifest: dict = {
        "milestone": "M4-emotion-marbert-onnx",
        "base_model": ckpt.get("base_name"),
        "max_len": seq_len,
        "labels": {"emotions": list(EMOTIONS), "needs": list(NEEDS)},
        "quantized": bool(quantize),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": {
            "epoch": int(ckpt.get("epoch", 0)),
            "val_macro_f1_tuned": float(ckpt.get("val_macro_f1", 0.0)),
        },
        "parity": {"fp32_max_abs_diff": round(fp32_diff, 6)},
        "files": {},
    }
    if fp32_diff > 2e-3:
        raise RuntimeError(f"fp32 ONNX does not match torch (max diff {fp32_diff:.4f})")

    final_path = fp32_path
    if quantize:
        quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path),
                         weight_type=QuantType.QInt8)
        int8_diff = _parity_check(model, int8_path, seq_len, "int8")
        manifest["parity"]["int8_max_abs_diff"] = round(int8_diff, 6)
        manifest["latency_ms"] = _benchmark(int8_path, seq_len)
        if int8_diff > 0.5:
            log.warning("large INT8 drift (%.3f); inspect before shipping", int8_diff)
        manifest["files"][int8_path.name] = {
            "bytes": int8_path.stat().st_size,
            "sha256": _sha256(int8_path),
        }
        final_path = int8_path
        if not keep_fp32:
            fp32_path.unlink(missing_ok=True)
    else:
        manifest["files"][fp32_path.name] = {
            "bytes": fp32_path.stat().st_size,
            "sha256": _sha256(fp32_path),
        }

    manifest["files"]["tokenizer/tokenizer.json"] = {
        "bytes": tokenizer_json.stat().st_size,
        "sha256": _sha256(tokenizer_json),
    }
    manifest["files"]["thresholds.json"] = {
        "bytes": thresholds_path.stat().st_size,
        "sha256": _sha256(thresholds_path),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("model dir ready: %s (final: %s, %.1f MB)",
             out_dir, final_path.name, final_path.stat().st_size / 1e6)
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", type=Path, required=True,
                    help="best_model.pt written by train_emotion.py --local-ckpt")
    ap.add_argument("--out", type=Path, required=True, help="artifact/model dir")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--no-quantize", action="store_true", help="keep fp32 ONNX (debug only)")
    ap.add_argument("--keep-fp32", action="store_true", help="keep the ~650 MB fp32 ONNX in --out")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        manifest = export(args.model_path, args.out, opset=args.opset,
                          quantize=not args.no_quantize, keep_fp32=args.keep_fp32,
                          max_len=args.max_len)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        log.error("%s", e)
        return 1
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
