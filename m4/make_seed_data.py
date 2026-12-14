"""Bootstrap weak-supervision training data for the M4 emotion classifier.

Generates short Egyptian-Arabic / MSA user messages, labeled with the M4 taxonomy
(8 emotions, 4 needs) through any OpenAI-compatible endpoint. With only
``LLM_API_KEY`` configured, it calls Gemini's OpenAI-compatible endpoint with
``gemini-2.5-flash``; ``LLM_BASE_URL`` / ``LLM_MODEL`` override those defaults.
The run is append-only and resumable: kill it, re-run it, it continues.

These labels are WEAK SUPERVISION, not ground truth. Before trusting the trained
model, hand-label ~100 messages and evaluate with ``train_emotion.py --val-data``.

Env
---
    LLM_API_KEY   required (Colab secret)
    LLM_BASE_URL  optional override; default Gemini OpenAI-compatible endpoint
    LLM_MODEL     optional override; default gemini-2.5-flash

Output JSONL: {"text": "...", "emotions": [...], "needs": [...]}

Usage
-----
    python make_seed_data.py --target 1200 --out data/generated.jsonl
    python make_seed_data.py --dry-run            # no network; validates prompt + bundled seed
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Sequence

from arabic import normalize_ar
from emotions import (
    EMOTIONS,
    NEEDS,
    detect_crisis,
    load_jsonl_dataset,
)

log = logging.getLogger("seed_data")

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-2.5-flash"
BUNDLED_SEED = Path(__file__).with_name("seed_examples.jsonl")
# A per-minute limit resets quickly; a server asking us to wait longer than this
# is almost certainly a daily/quota pause. Stop cleanly and keep the checkpoint.
# Error classification mirrors tagging.classify_llm_error: m4 runs standalone from
# Drive (with m2/) while tagging runs from m3/, so each module keeps its own copy.
MAX_RETRY_WAIT_SECONDS = 300.0

SITUATIONS: tuple[str, ...] = (
    "ضغط الشغل والمدير",
    "البطالة والبحث عن شغل",
    "الفلوس والديون",
    "العلاقة بالأهل",
    "الخلافات مع الشريك",
    "فقد شخص عزيز",
    "المرض والخوف من التحاليل",
    "الوحدة والاغتراب",
    "القلق من المستقبل",
    "الإحساس بالذنب بعد غلط",
    "الغضب وعدم القدرة على المسامحة",
    "الصلاة والإحساس بالبعد عن ربنا",
    "التوبة والرجوع للكنيسة",
    "الامتنان بعد فترة صعبة",
    "الفرح بخبر حلو",
    "التعب والإرهاق من غير سبب",
    "مقارنة النفس بالآخرين",
    "الخوف من الفشل والامتحانات",
    "الضغط من ناس مش فاهمة",
    "السلام الداخلي بعد قرار صعب",
)

_SYSTEM = f"""You create realistic training data for an Arabic (Egyptian dialect) pastoral-companion app.
Write short first-person chat messages that people actually send when they are struggling or grateful.
Rules:
- 80% Egyptian colloquial Arabic, 20% simple Modern Standard Arabic. No diacritics.
- Every message 3-30 words, natural, like a chat message. Occasional small typos are fine.
- emotions: 1-2 values from {list(EMOTIONS)}.
- needs: 1-2 values from {list(NEEDS)}.
- Never quote Bible verses, never write verse numbers, never mention self-harm, suicide, or harming others.
- Vary gender, age, and life situation. Do not repeat the same sentence pattern.
- Spread the emotion labels roughly evenly across the batch; do not default to anxiety for everything.
Return ONLY JSON: {{"items":[{{"text":"...","emotions":[],"needs":[]}}]}} with exactly the requested number of items."""


def _user_prompt(n: int, situations: Sequence[str], seed: int) -> str:
    picked = random.Random(seed).sample(list(situations), k=min(6, len(situations)))
    return (
        f"Write exactly {n} messages.\n"
        f"Situations to draw from: {'؛ '.join(picked)}.\n"
        "Allowed emotions: " + ", ".join(EMOTIONS) + ".\n"
        "Allowed needs: " + ", ".join(NEEDS) + ".\n"
        "Return only the JSON object."
    )


class DailyQuotaExhausted(Exception):
    pass


def llm_config(env: dict[str, str] | None = None) -> dict[str, str]:
    """Resolve the OpenAI-compatible endpoint. Only LLM_API_KEY is mandatory."""
    source = os.environ if env is None else env
    base_url = str(source.get("LLM_BASE_URL") or "").strip() or DEFAULT_BASE_URL
    model = str(source.get("LLM_MODEL") or "").strip() or DEFAULT_MODEL
    return {"base_url": base_url, "model": model}


def _walk_json(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def _retry_after_header(response) -> float | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = None
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        value = None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(str(value))
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def classify_llm_error(exc: BaseException) -> tuple[str, float | None]:
    """Return (kind, retry_after_seconds) for an OpenAI-compatible API failure.

    Gemini's OpenAI endpoint may wrap its error object in a top-level JSON array,
    and quota errors can contain both per-minute and per-day quotaIds plus a
    RetryInfo.retryDelay. Inspect the parsed body, not only str(exception).
    Kinds: daily, rate_limit, transient, fatal.
    """
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None

    raw_parts = [str(exc)]
    payloads: list = []
    body = getattr(exc, "body", None)
    if body is not None:
        payloads.append(body)
    if response is not None:
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            raw_parts.append(text)
            try:
                payloads.append(json.loads(text))
            except (ValueError, TypeError):
                pass
        json_method = getattr(response, "json", None)
        if callable(json_method):
            try:
                payloads.append(json_method())
            except Exception:
                pass

    normalized = []
    for payload in payloads:
        if isinstance(payload, str):
            raw_parts.append(payload)
            try:
                payload = json.loads(payload)
            except (ValueError, TypeError):
                continue
        normalized.append(payload)

    quota_ids: list[str] = []
    retry_candidates: list[float] = []
    for payload in normalized:
        for node in _walk_json(payload):
            quota_id = node.get("quotaId")
            if isinstance(quota_id, str):
                quota_ids.append(quota_id.lower())
            for key in ("retryDelay", "retry_delay"):
                delay_value = node.get(key)
                if isinstance(delay_value, str):
                    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)s\s*$", delay_value)
                    if match:
                        retry_candidates.append(float(match.group(1)))

    raw = " ".join(raw_parts)
    for match in re.finditer(r"retryDelay[\\\"':\s]+([0-9]+(?:\.[0-9]+)?)s", raw):
        try:
            retry_candidates.append(float(match.group(1)))
        except ValueError:
            pass

    header_wait = _retry_after_header(response)
    if header_wait is not None:
        retry_candidates.append(header_wait)
    retry_after = max(retry_candidates) if retry_candidates else None

    combined = (raw + " " + " ".join(quota_ids)).lower()
    daily_markers = (
        "perday", "per day", "per-day", "requests per day", "tokens per day",
        "input tokens per day", "daily limit", "daily quota", "quota will reset",
    )
    if any(marker in combined for marker in daily_markers):
        return "daily", retry_after

    name = type(exc).__name__.lower()
    if status == 429 or "ratelimit" in name or "resource_exhausted" in combined:
        return "rate_limit", retry_after
    if status == 408 or (status is not None and status >= 500):
        return "transient", retry_after
    if status is None and any(token in name for token in ("timeout", "connection", "connect", "network")):
        return "transient", retry_after
    return "fatal", retry_after


def make_client():
    api_key = str(os.environ.get("LLM_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set; add it to Colab Secrets with Notebook access")
    from openai import AsyncOpenAI
    cfg = llm_config()
    return AsyncOpenAI(
        api_key=api_key,
        base_url=cfg["base_url"],
        max_retries=0,
    )


def validate_items(items: Any, seen: set[str]) -> tuple[list[dict], list[str]]:
    """Validate one batch; returns accepted records and human-readable drop reasons."""
    kept: list[dict] = []
    dropped: list[str] = []
    if not isinstance(items, list):
        return [], ["items is not a list"]
    for raw in items:
        try:
            if not isinstance(raw, dict):
                raise ValueError("item is not an object")
            text = str(raw.get("text", "")).strip()
            emotions = raw.get("emotions") or []
            needs = raw.get("needs") or []
            if not text:
                raise ValueError("empty text")
            words = text.split()
            if not (2 <= len(words) <= 40):
                raise ValueError(f"length {len(words)} words")
            if not isinstance(emotions, list) or not isinstance(needs, list):
                raise ValueError("emotions/needs must be lists")
            if not (1 <= len(emotions) <= 2):
                raise ValueError(f"{len(emotions)} emotions")
            if not (1 <= len(needs) <= 2):
                raise ValueError(f"{len(needs)} needs")
            unknown = [x for x in emotions if x not in EMOTIONS] + [x for x in needs if x not in NEEDS]
            if unknown:
                raise ValueError(f"unknown labels {unknown}")
            if detect_crisis(text).level == "critical":
                raise ValueError("crisis content belongs to the guardrail, not training data")
            norm = normalize_ar(text)
            if not norm:
                raise ValueError("empty after normalization")
            if norm in seen:
                raise ValueError("duplicate")
        except (ValueError, TypeError) as e:
            dropped.append(f"{str(raw)[:60]!r}: {e}")
            continue
        seen.add(norm)
        kept.append({
            "text": text,
            "emotions": list(dict.fromkeys(emotions)),
            "needs": list(dict.fromkeys(needs)),
        })
    return kept, dropped


def _read_existing(path: Path) -> tuple[list[dict], set[str], int]:
    records: list[dict] = []
    seen: set[str] = set()
    unreadable = 0
    if not path.exists():
        return records, seen, unreadable
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            key = normalize_ar(str(rec["text"]))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            unreadable += 1
            log.warning("%s:%d: unreadable line", path.name, lineno)
            continue
        if key and key not in seen:
            seen.add(key)
            records.append(rec)
    return records, seen, unreadable


def _rewrite(path: Path, records: Sequence[dict]) -> None:
    """Replace the file with only valid lines (repairs a torn write after a disconnect)."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for item in records:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _append(path: Path, items: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _counts(records: Sequence[dict]) -> dict[str, dict[str, int]]:
    emo = {e: 0 for e in EMOTIONS}
    need = {n: 0 for n in NEEDS}
    for rec in records:
        for e in rec.get("emotions", []):
            emo[e] = emo.get(e, 0) + 1
        for n in rec.get("needs", []):
            need[n] = need.get(n, 0) + 1
    return {"emotions": emo, "needs": need}


def _seed_bundled(path: Path, seen: set[str]) -> list[dict]:
    if not BUNDLED_SEED.exists():
        log.warning("bundled seed file missing: %s", BUNDLED_SEED)
        return []
    added: list[dict] = []
    for line in BUNDLED_SEED.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = normalize_ar(rec["text"])
        if key not in seen:
            seen.add(key)
            added.append(rec)
    if added:
        _append(path, added)
        log.info("seeded %d hand-written examples from %s", len(added), BUNDLED_SEED.name)
    return added


async def _call(client, model: str, system: str, user: str) -> str:
    response = await client.chat.completions.create(
        model=model,
        temperature=1.0,
        timeout=180,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return response.choices[0].message.content or ""


def _parse_batch(raw: str) -> list[Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    data = json.loads(text)
    if isinstance(data, dict):
        return data.get("items") or data.get("data") or []
    if isinstance(data, list):
        return data
    return []


async def generate_async(target: int, out: Path, *, rpm: float = 8.0, batch: int = 25,
                         max_requests: int = 240, include_bundled: bool = True,
                         situations: Sequence[str] = SITUATIONS, seed: int = 7,
                         client=None, model: str | None = None) -> dict:
    """Grow `out` until it holds `target` valid records. Never overwrites existing lines."""
    if target <= 0:
        raise ValueError("target must be positive")
    if batch <= 0:
        raise ValueError("batch must be positive")
    cfg = llm_config()
    model = model or cfg["model"]
    records, seen, unreadable = _read_existing(out)
    if unreadable:
        _rewrite(out, records)
        log.warning("repaired %s: dropped %d unreadable lines", out.name, unreadable)
    if include_bundled:
        records.extend(_seed_bundled(out, seen))
    if client is None:
        client = make_client()
    log.info("start: %d existing, target %d, model %s", len(records), target, model)

    total_dropped: list[str] = []
    requests_made = 0
    consecutive_failures = 0
    malformed_batches = 0
    stopped_reason: str | None = None
    delay = 60.0 / max(1.0, rpm)

    while len(records) < target and requests_made < max_requests:
        need = min(batch, target - len(records))
        started = time.monotonic()
        requests_made += 1
        try:
            raw = await _call(client, model, _SYSTEM, _user_prompt(need, situations, seed + requests_made))
        except Exception as e:  # noqa: BLE001 - we must classify API failures into quota vs transient
            kind, retry_after = classify_llm_error(e)
            if kind == "daily":
                log.error("daily quota exhausted after %d records; re-run when it resets", len(records))
                stopped_reason = "daily_quota"
                break
            if kind == "fatal":
                log.error("LLM request failed permanently (%s: %s)", type(e).__name__, str(e)[:300])
                stopped_reason = f"fatal:{type(e).__name__}"
                break
            if retry_after is not None and retry_after > MAX_RETRY_WAIT_SECONDS:
                log.error("quota/rate-limit window is %.0fs (> %.0fs); stopping at %d records",
                          retry_after, MAX_RETRY_WAIT_SECONDS, len(records))
                stopped_reason = "quota_window"
                break
            consecutive_failures += 1
            if consecutive_failures >= 5:
                log.error("5 consecutive failures; stopping")
                stopped_reason = "transient_failures"
                break
            wait = retry_after if retry_after is not None else min(60.0, 4.0 * 2 ** (consecutive_failures - 1))
            wait = min(max(0.0, float(wait)), MAX_RETRY_WAIT_SECONDS) + random.uniform(0, 1.5)
            log.warning("request %d failed (%s: %s); retrying in %.1fs",
                        requests_made, type(e).__name__, str(e)[:160], wait)
            await asyncio.sleep(wait)
            continue

        consecutive_failures = 0
        try:
            items = _parse_batch(raw)
            kept, dropped = validate_items(items, seen)
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            malformed_batches += 1
            log.warning("request %d returned unusable JSON (%s); continuing", requests_made, e)
            elapsed = time.monotonic() - started
            await asyncio.sleep(max(0.0, delay - elapsed) + random.uniform(0, 0.5))
            continue

        total_dropped.extend(dropped)
        if kept:
            _append(out, kept)
            records.extend(kept)
        log.info("request %d: +%d kept (+%d dropped) -> %d/%d",
                 requests_made, len(kept), len(dropped), len(records), target)
        elapsed = time.monotonic() - started
        await asyncio.sleep(max(0.0, delay - elapsed) + random.uniform(0, 0.5))

    counts = _counts(records)
    report = {
        "out": str(out),
        "total": len(records),
        "target": target,
        "requests": requests_made,
        "model": model,
        "base_url": cfg["base_url"],
        "malformed_batches": malformed_batches,
        "stopped_reason": stopped_reason,
        "dropped_this_run": len(total_dropped),
        "drops_examples": total_dropped[:10],
        "counts": counts,
        "missing_labels": [e for e, c in counts["emotions"].items() if c == 0]
        + [n for n, c in counts["needs"].items() if c == 0],
    }
    if len(records) < target:
        log.warning("stopped at %d/%d records", len(records), target)
    return report


def generate_sync(target: int, out: Path, **kwargs) -> dict:
    return asyncio.run(generate_async(target, out, **kwargs))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=1200)
    ap.add_argument("--out", type=Path, default=Path("generated.jsonl"))
    ap.add_argument("--rpm", type=float, default=8.0, help="requests per minute (free tier: ~10)")
    ap.add_argument("--batch", type=int, default=25, help="messages per request")
    ap.add_argument("--max-requests", type=int, default=240)
    ap.add_argument("--no-bundled", action="store_true", help="do not prepend seed_examples.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="validate prompt + bundled seed, no network")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)

    if args.dry_run:
        print("SYSTEM PROMPT:\n" + _SYSTEM + "\n")
        print("USER PROMPT EXAMPLE:\n" + _user_prompt(args.batch, SITUATIONS, 1) + "\n")
        examples = load_jsonl_dataset(BUNDLED_SEED)
        print(f"bundled seed OK: {len(examples)} examples, labels covered: "
              f"{sorted({e for ex in examples for e in ex.emotions})}")
        return 0

    if not os.environ.get("LLM_API_KEY"):
        log.error("LLM_API_KEY is not set (Colab secret). Use --dry-run to check the prompt offline.")
        return 1
    report = generate_sync(args.target, args.out, rpm=args.rpm, batch=args.batch,
                           max_requests=args.max_requests,
                           include_bundled=not args.no_bundled)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
