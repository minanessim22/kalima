"""Fine-tune MARBERTv2 into a multi-label emotion + needs classifier for Arabic chat text.

Architecture
------------
    MARBERTv2  ->  [CLS] hidden state  ->  +--> emotion head (8 logits)
                                           +--> need head    (4 logits)
     Loss = BCEWithLogits(emotion) + BCEWithLogits(need)

Labels are multi-label because a message can be "guilt + anger" and need both
comfort and guidance. Inputs are normalized with ``arabic.normalize_ar`` (same
function the ONNX runtime uses), so train/serve skew is a unit-test concern, not
a surprise in production.

Artifacts (small, safe to keep on Drive)
----------------------------------------
    out/tokenizer/            HF tokenizer files (runtime reads tokenizer.json)
    out/labels.json           label order baked into the exported ONNX graph
    out/thresholds.json       per-label thresholds tuned on the validation split
    out/training_report.json  config, history, per-label metrics
    out/best_heads.pt         heads only (~50 KB)

The full fine-tuned model (~650 MB) is written to a LOCAL path (``--local-ckpt``,
default: system temp). ``export_onnx.py`` consumes it in the same session, so run
training + export in one Colab run. If the runtime dies in between, retrain
(4 epochs is ~10-15 min on a T4).

Honest evaluation
-----------------
The generated seed labels are weak supervision, not ground truth. Before trusting
the reported macro-F1, hand-label ~100 messages and pass them with ``--val-data``.

Usage
-----
    python train_emotion.py --data data/generated.jsonl --out /content/drive/MyDrive/kalima/work/emotion_m4
    python train_emotion.py --data data/generated.jsonl --out /tmp/x --dry-run   # tiny model, 2 steps
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModel, AutoTokenizer
except ImportError as e:  # pragma: no cover - environment guard
    raise SystemExit(
        "train_emotion.py needs torch + transformers:\n"
        "  pip install -q torch transformers"
    ) from e

from emotions import (
    EMOTIONS,
    NEEDS,
    DatasetError,
    Example,
    Thresholds,
    dataset_counts,
    load_jsonl_dataset,
)

log = logging.getLogger("train_emotion")

TINY_BASE = "hf-internal-testing/tiny-random-bert"


# --------------------------------------------------------------------------------------
# Config / model
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TrainConfig:
    data: Path
    out: Path
    base: str = "UBC-NLP/MARBERTv2"
    epochs: int = 4
    batch: int = 16
    grad_accum: int = 2
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.06
    max_len: int = 128
    val_frac: float = 0.12
    seed: int = 42
    device: str = "auto"
    local_ckpt: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "rafiq_emotion_ckpt")
    val_data: Path | None = None
    max_steps: int | None = None
    patience: int = 2
    gradient_checkpointing: bool = False


class Heads(torch.nn.Module):
    """Dropout + one linear head per task."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.dropout = torch.nn.Dropout(0.1)
        self.emotion = torch.nn.Linear(hidden_size, len(EMOTIONS))
        self.need = torch.nn.Linear(hidden_size, len(NEEDS))

    def forward(self, pooled: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        x = self.dropout(pooled)
        return self.emotion(x), self.need(x)


class EmotionModel(torch.nn.Module):
    """Base encoder + two heads. Exported to ONNX by export_onnx.py."""

    def __init__(self, base: "torch.nn.Module", hidden_size: int):
        super().__init__()
        self.base = base
        self.heads = Heads(hidden_size)

    def forward(self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor"
                ) -> tuple["torch.Tensor", "torch.Tensor"]:
        out = self.base(input_ids=input_ids, attention_mask=attention_mask)
        return self.heads(out.last_hidden_state[:, 0, :])


def _init_heads(model: EmotionModel) -> None:
    for head in (model.heads.emotion, model.heads.need):
        torch.nn.init.normal_(head.weight, std=0.02)
        torch.nn.init.zeros_(head.bias)


def _pick_device(name: str) -> "torch.device":
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_scaler(enabled: bool):
    try:  # torch >= 2.4
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def split_examples(examples: list[Example], val_frac: float, seed: int,
                   val_data: Path | None) -> tuple[list[Example], list[Example]]:
    if val_data is not None:
        holdout = load_jsonl_dataset(val_data)
        overlap = {ex.normalized for ex in examples} & {ex.normalized for ex in holdout}
        if overlap:
            log.warning("%d texts appear in BOTH train and holdout", len(overlap))
        return list(examples), holdout
    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_frac)))
    if len(shuffled) - n_val < 8:
        raise DatasetError(f"dataset too small to train: {len(shuffled)} examples")
    return shuffled[n_val:], shuffled[:n_val]


def _encode(tokenizer, examples: list[Example], max_len: int
            ) -> tuple["torch.Tensor", "torch.Tensor"]:
    texts = [ex.normalized for ex in examples]
    enc = tokenizer(texts, padding="max_length", truncation=True,
                    max_length=max_len, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def _targets(examples: list[Example]) -> tuple["torch.Tensor", "torch.Tensor"]:
    emo_index = {label: i for i, label in enumerate(EMOTIONS)}
    need_index = {label: i for i, label in enumerate(NEEDS)}
    ye = torch.zeros(len(examples), len(EMOTIONS))
    yn = torch.zeros(len(examples), len(NEEDS))
    for row, ex in enumerate(examples):
        for label in ex.emotions:
            ye[row, emo_index[label]] = 1.0
        for label in ex.needs:
            yn[row, need_index[label]] = 1.0
    return ye, yn


# --------------------------------------------------------------------------------------
# Metrics / thresholds (pure numpy)
# --------------------------------------------------------------------------------------
def _per_label_f1(prob: np.ndarray, gold: np.ndarray, thresholds: np.ndarray | float,
                  labels: tuple[str, ...]) -> dict[str, float]:
    pred = prob >= thresholds
    gold_bool = gold.astype(bool)
    out: dict[str, float] = {}
    for j, label in enumerate(labels):
        tp = int(np.sum(pred[:, j] & gold_bool[:, j]))
        fp = int(np.sum(pred[:, j] & ~gold_bool[:, j]))
        fn = int(np.sum(~pred[:, j] & gold_bool[:, j]))
        denom = 2 * tp + fp + fn
        out[label] = 0.0 if denom == 0 else (2 * tp) / denom
    return out


def _macro_f1(per_label: dict[str, float], gold: np.ndarray) -> float:
    support = gold.sum(axis=0)
    values = [f1 for f1, sup in zip(per_label.values(), support) if sup > 0]
    return float(sum(values) / len(values)) if values else 0.0


def tune_thresholds(prob: np.ndarray, gold: np.ndarray, labels: tuple[str, ...],
                    grid: tuple[float, ...] = tuple(round(0.15 + 0.05 * i, 2) for i in range(15))
                    ) -> dict[str, float]:
    """Per-label threshold maximising F1, with a tie-break towards 0.5 (less overfit)."""
    gold_bool = gold.astype(bool)
    chosen: dict[str, float] = {}
    for j, label in enumerate(labels):
        if int(gold_bool[:, j].sum()) == 0:
            chosen[label] = 0.5
            continue
        best_t, best_f = 0.5, -1.0
        for t in grid:
            tp = int(np.sum((prob[:, j] >= t) & gold_bool[:, j]))
            fp = int(np.sum((prob[:, j] >= t) & ~gold_bool[:, j]))
            fn = int(np.sum((prob[:, j] < t) & gold_bool[:, j]))
            denom = 2 * tp + fp + fn
            f1 = 0.0 if denom == 0 else (2 * tp) / denom
            if f1 > best_f + 1e-9 or (abs(f1 - best_f) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
                best_t, best_f = t, f1
        chosen[label] = float(best_t)
    return chosen


def _ordered(thresholds: dict[str, float], labels: tuple[str, ...]) -> np.ndarray:
    return np.asarray([thresholds[label] for label in labels], dtype=np.float64)


def score_split(prob_emotion: np.ndarray, prob_need: np.ndarray,
                gold_emotion: np.ndarray, gold_need: np.ndarray,
                thresholds: Thresholds | None = None) -> dict:
    if thresholds is None:
        th_emo: np.ndarray | float = 0.5
        th_need: np.ndarray | float = 0.5
    else:
        th_emo = _ordered(dict(thresholds.emotions), EMOTIONS)
        th_need = _ordered(dict(thresholds.needs), NEEDS)
    per_emo = _per_label_f1(prob_emotion, gold_emotion, th_emo, EMOTIONS)
    per_need = _per_label_f1(prob_need, gold_need, th_need, NEEDS)
    macro_emo = _macro_f1(per_emo, gold_emotion)
    macro_need = _macro_f1(per_need, gold_need)
    return {
        "emotions": {"macro_f1": round(macro_emo, 4), "per_label": {k: round(v, 4) for k, v in per_emo.items()}},
        "needs": {"macro_f1": round(macro_need, 4), "per_label": {k: round(v, 4) for k, v in per_need.items()}},
        "macro_f1": round((macro_emo + macro_need) / 2, 4),
    }


@torch.no_grad()
def _predict(model: EmotionModel, loader: DataLoader, device: "torch.device",
             use_amp: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    emo_chunks: list["torch.Tensor"] = []
    need_chunks: list["torch.Tensor"] = []
    for input_ids, attention_mask, _, _ in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            emotion_logits, need_logits = model(input_ids, attention_mask)
        emo_chunks.append(torch.sigmoid(emotion_logits.float()).cpu())
        need_chunks.append(torch.sigmoid(need_logits.float()).cpu())
    return (
        torch.cat(emo_chunks).numpy().astype(np.float64),
        torch.cat(need_chunks).numpy().astype(np.float64),
    )


# --------------------------------------------------------------------------------------
# Train
# --------------------------------------------------------------------------------------
def _save_best(model: EmotionModel, cfg: TrainConfig, epoch: int, macro_f1: float,
               thresholds: Thresholds) -> Path:
    cfg.local_ckpt.mkdir(parents=True, exist_ok=True)
    path = cfg.local_ckpt / "best_model.pt"
    torch.save({
        "base": model.base.state_dict(),
        "heads": model.heads.state_dict(),
        "base_name": cfg.base,
        "max_len": cfg.max_len,
        "epoch": epoch,
        "val_macro_f1": macro_f1,
        "thresholds": thresholds.to_dict(),
    }, path)
    torch.save({
        "heads": model.heads.state_dict(),
        "base_name": cfg.base,
        "max_len": cfg.max_len,
        "epoch": epoch,
        "val_macro_f1": macro_f1,
        "thresholds": thresholds.to_dict(),
    }, cfg.out / "best_heads.pt")
    return path


def train(cfg: TrainConfig) -> dict:
    """Fine-tune, tune thresholds, write runtime artifacts. Returns a JSON-safe summary."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    cfg.out.mkdir(parents=True, exist_ok=True)

    examples = load_jsonl_dataset(cfg.data)
    train_ex, val_ex = split_examples(examples, cfg.val_frac, cfg.seed, cfg.val_data)
    log.info("train=%d val=%d examples | label counts: %s", len(train_ex), len(val_ex),
             dataset_counts(train_ex))
    missing = [e for e in EMOTIONS if not any(e in ex.emotions for ex in train_ex)]
    if missing:
        log.warning("labels with no training examples: %s", missing)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "[PAD]" if "[PAD]" in tokenizer.get_vocab() else tokenizer.eos_token
    tokenizer.save_pretrained(str(cfg.out / "tokenizer"))

    ids_tr, mask_tr = _encode(tokenizer, train_ex, cfg.max_len)
    ids_va, mask_va = _encode(tokenizer, val_ex, cfg.max_len)
    ye_tr, yn_tr = _targets(train_ex)
    ye_va, yn_va = _targets(val_ex)

    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        TensorDataset(ids_tr, mask_tr, ye_tr, yn_tr),
        batch_size=cfg.batch, shuffle=True, drop_last=False,
        num_workers=0, generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(ids_va, mask_va, ye_va, yn_va),
        batch_size=64, shuffle=False, num_workers=0,
    )

    device = _pick_device(cfg.device)
    base = AutoModel.from_pretrained(cfg.base)
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable()
        base.config.use_cache = False
    model = EmotionModel(base, base.config.hidden_size)
    _init_heads(model)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("device=%s base=%s params=%.1fM", device, cfg.base, n_params / 1e6)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = math.ceil(
        min(len(train_loader), cfg.max_steps or len(train_loader)) / cfg.grad_accum
    )
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, int(total_steps * cfg.warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = _make_scaler(use_amp)

    best_f1 = -1.0
    best_epoch = 0
    best_thresholds = Thresholds(
        emotions={e: 0.5 for e in EMOTIONS},
        needs={n: 0.5 for n in NEEDS},
        max_len=cfg.max_len,
    )
    history: list[dict] = []
    patience = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        started = time.time()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (input_ids, attention_mask, ye, yn) in enumerate(train_loader, 1):
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            ye = ye.to(device, non_blocking=True)
            yn = yn.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                emotion_logits, need_logits = model(input_ids, attention_mask)
                loss = (F.binary_cross_entropy_with_logits(emotion_logits, ye)
                        + F.binary_cross_entropy_with_logits(need_logits, yn))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            scaler.scale(loss).backward()
            running_loss += float(loss.detach())
            n_batches += 1
            if step % cfg.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if cfg.max_steps and step >= cfg.max_steps:
                break
            if step % 50 == 0:
                log.info("epoch %d step %d/%d loss %.4f", epoch, step, len(train_loader),
                         running_loss / max(1, n_batches))

        prob_emo, prob_need = _predict(model, val_loader, device, use_amp)
        at_half = score_split(prob_emo, prob_need, ye_va.numpy(), yn_va.numpy(), None)
        emo_th = tune_thresholds(prob_emo, ye_va.numpy(), EMOTIONS)
        need_th = tune_thresholds(prob_need, yn_va.numpy(), NEEDS)
        cand = Thresholds(emotions=emo_th, needs=need_th, max_len=cfg.max_len)
        tuned = score_split(prob_emo, prob_need, ye_va.numpy(), yn_va.numpy(), cand)
        elapsed = time.time() - started
        record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            "val_macro_f1_at_0.5": at_half["macro_f1"],
            "val_macro_f1_tuned": tuned["macro_f1"],
            "val_emotions_per_label": tuned["emotions"]["per_label"],
            "val_needs_per_label": tuned["needs"]["per_label"],
            "seconds": round(elapsed, 1),
        }
        history.append(record)
        log.info("epoch %d: loss %.4f | val F1@0.5 %.4f | tuned %.4f | %.0fs",
                 epoch, record["train_loss"], record["val_macro_f1_at_0.5"],
                 record["val_macro_f1_tuned"], elapsed)

        if tuned["macro_f1"] > best_f1:
            best_f1 = tuned["macro_f1"]
            best_epoch = epoch
            best_thresholds = cand
            _save_best(model, cfg, epoch, best_f1, best_thresholds)
            log.info("new best -> epoch %d (macro F1 %.4f)", epoch, best_f1)
            patience = 0
        else:
            patience += 1
            if patience >= cfg.patience:
                log.info("early stopping after %d epochs without improvement", patience)
                break

    best_thresholds = Thresholds(
        emotions=dict(best_thresholds.emotions),
        needs=dict(best_thresholds.needs),
        max_len=cfg.max_len,
    )
    (cfg.out / "thresholds.json").write_text(
        json.dumps(best_thresholds.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    (cfg.out / "labels.json").write_text(
        json.dumps({"emotions": list(EMOTIONS), "needs": list(NEEDS)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    report = {
        "milestone": "M4-emotion-marbert-onnx",
        "base_model": cfg.base,
        "max_len": cfg.max_len,
        "device": str(device),
        "params_millions": round(n_params / 1e6, 2),
        "train_examples": len(train_ex),
        "val_examples": len(val_ex),
        "val_is_holdout": cfg.val_data is not None,
        "label_counts_train": dataset_counts(train_ex),
        "best_epoch": best_epoch,
        "best_val_macro_f1_tuned": best_f1,
        "history": history,
        "thresholds": best_thresholds.to_dict(),
        "notes": [
            "Macro-F1 is computed on the same split used to tune thresholds; treat it as optimistic.",
            "Pass --val-data with hand-labeled examples for an honest number before shipping.",
            "Seed labels from make_seed_data.py are weak supervision, not ground truth.",
        ],
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
    }
    (cfg.out / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "out": str(cfg.out),
        "best_model": str(cfg.local_ckpt / "best_model.pt"),
        "best_epoch": best_epoch,
        "best_val_macro_f1_tuned": best_f1,
        "thresholds": best_thresholds.to_dict(),
        "history": history,
    }


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _parse_args(argv: list[str] | None = None) -> TrainConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="JSONL with text/emotions/needs")
    ap.add_argument("--out", type=Path, required=True, help="artifact dir (Drive)")
    ap.add_argument("--base", default="UBC-NLP/MARBERTv2")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--local-ckpt", type=Path, default=None,
                    help="local dir for the ~650 MB best_model.pt (default: system temp)")
    ap.add_argument("--val-data", type=Path, default=None, help="human-labeled holdout JSONL")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="tiny model + 2 steps to verify the code path")
    a = ap.parse_args(argv)

    if a.dry_run:
        local = Path(tempfile.mkdtemp(prefix="rafiq_emotion_dry_"))
        return TrainConfig(
            data=a.data, out=a.out, base=TINY_BASE, epochs=1, batch=4, grad_accum=1,
            lr=1e-3, max_len=64, val_frac=0.25, seed=a.seed, device="cpu",
            local_ckpt=local, max_steps=2, gradient_checkpointing=False,
        )
    return TrainConfig(
        data=a.data, out=a.out, base=a.base, epochs=a.epochs, batch=a.batch,
        grad_accum=a.grad_accum, lr=a.lr, weight_decay=a.weight_decay,
        warmup_frac=a.warmup_frac, max_len=a.max_len, val_frac=a.val_frac,
        seed=a.seed, device=a.device,
        local_ckpt=a.local_ckpt or (Path(tempfile.gettempdir()) / "rafiq_emotion_ckpt"),
        val_data=a.val_data, patience=a.patience,
        gradient_checkpointing=a.gradient_checkpointing,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = _parse_args(argv)
    log.info("config: %s", cfg)
    try:
        result = train(cfg)
    except (DatasetError, FileNotFoundError, ValueError, RuntimeError) as e:
        log.error("%s", e)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
