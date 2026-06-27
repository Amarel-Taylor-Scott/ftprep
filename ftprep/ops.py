"""Dataset operations: dedup, split, stats, filter, merge.

Everything here is *deterministic* — record identity and split assignment come
from a SHA1 over canonical JSON (``sort_keys=True``), never from ``random`` — so
the same input always produces the same output, on any machine, every run.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional

from .formats import detect_format, to_chat


def _digest(value: Any) -> str:
    """Stable SHA1 hex of *value* via canonical (sorted-key) JSON."""
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def text_of(rec: Any) -> str:
    """Return the record's text: every chat message's content, joined.

    Falls back to a canonical JSON dump for records that aren't chat-convertible.
    """
    try:
        chat = to_chat(rec)
    except ValueError:
        return json.dumps(rec, sort_keys=True, ensure_ascii=False)
    parts = []
    for msg in chat.get("messages", []):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content", "")
        parts.append(content if isinstance(content, str)
                     else json.dumps(content, ensure_ascii=False))
    return "\n".join(parts)


def dedup(records, key: Optional[str] = None) -> List[Any]:
    """Drop later records whose signature was already seen; preserve order.

    The signature is the SHA1 of the whole record, or of ``rec[key]`` when
    *key* is given (e.g. to collapse rows that share a prompt). The first
    occurrence wins.
    """
    seen = set()
    out = []
    for rec in records:
        value = rec.get(key) if (key is not None and isinstance(rec, dict)) else rec
        h = _digest(value)
        if h in seen:
            continue
        seen.add(h)
        out.append(rec)
    return out


def split(records, ratios: Dict[str, float], key: Optional[str] = None) -> Dict[str, List[Any]]:
    """Partition *records* into named buckets by deterministic hashing.

    Each record hashes to a float in ``[0, 1]`` (first 8 hex of its SHA1 over
    ``0xffffffff``) and lands in the bucket whose cumulative, normalized ratio
    span contains it. Buckets with a non-positive ratio are omitted. The same
    record always lands in the same bucket regardless of input order, and every
    record is placed exactly once (bucket counts sum to ``len(records)``).
    *key* hashes only ``rec[key]``, keeping records that share it together.
    """
    names = [n for n, r in ratios.items() if r > 0]
    total = sum(ratios[n] for n in names)
    if not names or total <= 0:
        raise ValueError("split ratios must include a positive value")

    # Cumulative upper bounds in (0, 1]; the last is exactly 1.0 by construction.
    bounds = []
    acc = 0.0
    for n in names:
        acc += ratios[n] / total
        bounds.append((n, acc))

    buckets: Dict[str, List[Any]] = {n: [] for n in names}
    for rec in records:
        value = rec.get(key) if (key is not None and isinstance(rec, dict)) else rec
        h = int(_digest(value)[:8], 16) / 0xffffffff  # in [0, 1]
        for n, upper in bounds:
            if h < upper:
                buckets[n].append(rec)
                break
        else:
            buckets[names[-1]].append(rec)  # h == 1.0 floating edge -> last bucket
    return buckets


def _percentile(values, pct: float) -> int:
    """Nearest-rank *pct*th percentile of *values* (0 if empty)."""
    if not values:
        return 0
    ordered = sorted(values)
    k = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[k - 1]


def stats(records) -> Dict[str, Any]:
    """Summarize *records*.

    Returns ``records``, ``formats`` (count by detected shape), ``roles`` (count
    by role across chat messages), ``duplicates`` (exact repeats), and token
    figures (``tokens = len(text_of) // 4``): total, avg, p50, p90, max.
    """
    formats: Dict[str, int] = {}
    roles: Dict[str, int] = {}
    tokens: List[int] = []
    seen = set()
    duplicates = 0

    for rec in records:
        formats[detect_format(rec)] = formats.get(detect_format(rec), 0) + 1
        try:
            for msg in to_chat(rec).get("messages", []):
                if isinstance(msg, dict):
                    role = msg.get("role", "?")
                    roles[role] = roles.get(role, 0) + 1
        except ValueError:
            pass  # unknown shape contributes no roles
        tokens.append(len(text_of(rec)) // 4)
        h = _digest(rec)
        if h in seen:
            duplicates += 1
        seen.add(h)

    return {
        "records": len(records),
        "formats": formats,
        "roles": roles,
        "duplicates": duplicates,
        "tokens_total": sum(tokens),
        "tokens_avg": round(sum(tokens) / len(tokens), 1) if tokens else 0,
        "tokens_p50": _percentile(tokens, 50),
        "tokens_p90": _percentile(tokens, 90),
        "tokens_max": max(tokens) if tokens else 0,
    }


def filter_records(records, min_chars: int = 0, max_chars: Optional[int] = None,
                   require_fields=None, drop_empty: bool = True) -> List[Any]:
    """Keep records whose text length and fields satisfy the constraints.

    Length is ``len(text_of(rec))``. ``drop_empty`` removes zero-length records;
    ``require_fields`` keeps only records that contain every named field.
    """
    out = []
    for rec in records:
        length = len(text_of(rec))
        if drop_empty and length == 0:
            continue
        if length < min_chars:
            continue
        if max_chars is not None and length > max_chars:
            continue
        if require_fields:
            if not isinstance(rec, dict) or any(f not in rec for f in require_fields):
                continue
        out.append(rec)
    return out


def merge(paths_or_lists, dedup_flag: bool = False) -> List[Any]:
    """Combine several sources into one list (optionally dedup'd).

    Each item may be a list of records or a path to a ``.jsonl`` file.
    """
    from .io import load  # local import keeps the io<->ops dependency one-way

    combined: List[Any] = []
    for item in paths_or_lists:
        combined.extend(load(item) if isinstance(item, str) else item)
    if dedup_flag:
        combined = dedup(combined)
    return combined
