"""UNG node adapters for ftprep: pure, JSON-port wrappers over the public API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .formats import convert, detect_format, validate_record
from .ops import dedup, filter_records, merge, split, stats

_TAGS = ["license.mit", "runtime.python", "dependency-free"]


def ung_convert(record: Any, to: str, from_format: str = "auto") -> Dict[str, Any]:
    """Convert one training record between chat, instruction, and completion shapes."""
    fmt = None if from_format == "auto" else from_format
    return {"converted": convert(record, to, fmt=fmt)}


def ung_detect(record: Any) -> Dict[str, str]:
    """Detect a training record's shape (chat, instruction, completion, text, unknown)."""
    return {"format": detect_format(record)}


def ung_validate(records: List[Any]) -> Dict[str, Any]:
    """Validate training records; report per-record problems and valid/invalid counts."""
    problems = []
    for i, rec in enumerate(records):
        issues = validate_record(rec)
        if issues:
            problems.append({"index": i, "problems": issues})
    return {
        "valid_count": len(records) - len(problems),
        "invalid_count": len(problems),
        "problems": problems,
    }


def ung_dedup(records: List[Any], key: Optional[str] = None) -> Dict[str, Any]:
    """Drop duplicate records (whole-record or by-field SHA1), keeping the first seen."""
    kept = dedup(records, key=key)
    return {"records": kept, "removed": len(records) - len(kept)}


def ung_split(
    records: List[Any],
    train: float = 0.8,
    val: float = 0.1,
    test: float = 0.1,
    key: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically split records into train/val/test buckets by content hash."""
    buckets = split(records, {"train": train, "val": val, "test": test}, key=key)
    return {
        "train": buckets.get("train", []),
        "val": buckets.get("val", []),
        "test": buckets.get("test", []),
    }


def ung_stats(records: List[Any]) -> Dict[str, Any]:
    """Summarize records: counts, formats, roles, duplicates, and token spread."""
    return {"stats": stats(records)}


def ung_filter(
    records: List[Any],
    min_chars: int = 0,
    max_chars: Optional[int] = None,
    require_fields: Optional[List[str]] = None,
    drop_empty: bool = True,
) -> Dict[str, Any]:
    """Keep records whose text length and required fields satisfy the constraints."""
    kept = filter_records(records, min_chars=min_chars, max_chars=max_chars,
                          require_fields=require_fields, drop_empty=drop_empty)
    return {"records": kept, "removed": len(records) - len(kept)}


def ung_merge(record_lists: List[List[Any]], dedup_flag: bool = False) -> Dict[str, Any]:
    """Concatenate several record lists into one, optionally dropping exact duplicates."""
    return {"records": merge(record_lists, dedup_flag=dedup_flag)}


def _port(name: str, type_id: str, description: str) -> Dict[str, str]:
    return {"name": name, "type_id": type_id, "description": description}


def _param(name, value_type, default, required=False, choices=None):
    spec = {"name": name, "value_type": value_type, "default": default, "required": required}
    if choices is not None:
        spec["choices"] = choices
    return spec


def _node(fn, action, capability, summary, inputs, outputs, parameters=()):
    return {
        "fn": fn,
        "id": "amarel.ftprep." + action,
        "capabilities": [capability],
        "summary": summary,
        "inputs": list(inputs),
        "outputs": list(outputs),
        "parameters": list(parameters),
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": list(_TAGS),
    }


_JSON = "amarel.types.json-value"
_RECORDS = "amarel.types.records"
_SHAPES = ["chat", "instruction", "completion"]

NODES = [
    _node(
        ung_convert,
        "convert-record",
        "dataset.convert-record",
        "Convert one fine-tuning record between chat, instruction, and completion shapes.",
        [_port("record", _JSON, "A training record in any supported shape.")],
        [_port("converted", _JSON, "The record in the target shape.")],
        [_param("to", "string", None, required=True, choices=_SHAPES),
         _param("from_format", "string", "auto", choices=["auto"] + _SHAPES + ["text"])],
    ),
    _node(
        ung_detect,
        "detect-format",
        "dataset.detect-format",
        "Detect a training record's shape from its fields.",
        [_port("record", _JSON, "A training record.")],
        [_port("format", _JSON, "chat, instruction, completion, text, or unknown.")],
    ),
    _node(
        ung_validate,
        "validate-records",
        "dataset.validate",
        "Validate training records and report per-record problems.",
        [_port("records", _RECORDS, "Training records.")],
        [_port("valid_count", _JSON, "Number of valid records."),
         _port("invalid_count", _JSON, "Number of invalid records."),
         _port("problems", _JSON, "List of {index, problems} for invalid records.")],
    ),
    _node(
        ung_dedup,
        "dedup-records",
        "dataset.dedup",
        "Drop duplicate records (whole-record or by-field SHA1), keeping the first seen.",
        [_port("records", _RECORDS, "Training records.")],
        [_port("records", _RECORDS, "Records with duplicates removed."),
         _port("removed", _JSON, "How many duplicates were dropped.")],
        [_param("key", "string", None)],
    ),
    _node(
        ung_split,
        "split-records",
        "dataset.split",
        "Deterministically split records into train/val/test buckets by content hash.",
        [_port("records", _RECORDS, "Training records.")],
        [_port("train", _RECORDS, "Training bucket."),
         _port("val", _RECORDS, "Validation bucket."),
         _port("test", _RECORDS, "Test bucket.")],
        [_param("train", "number", 0.8), _param("val", "number", 0.1),
         _param("test", "number", 0.1), _param("key", "string", None)],
    ),
    _node(
        ung_stats,
        "stats-records",
        "dataset.stats",
        "Summarize records: counts, formats, roles, duplicates, and token spread.",
        [_port("records", _RECORDS, "Training records.")],
        [_port("stats", _JSON, "Summary statistics dict.")],
    ),
    _node(
        ung_filter,
        "filter-records",
        "dataset.filter",
        "Keep records whose text length and required fields satisfy the constraints.",
        [_port("records", _RECORDS, "Training records.")],
        [_port("records", _RECORDS, "Records that passed the filters."),
         _port("removed", _JSON, "How many records were filtered out.")],
        [_param("min_chars", "integer", 0), _param("max_chars", "integer", None),
         _param("require_fields", "json", None),
         _param("drop_empty", "boolean", True, choices=[True, False])],
    ),
    _node(
        ung_merge,
        "merge-records",
        "dataset.merge",
        "Concatenate several record lists into one, optionally dropping exact duplicates.",
        [_port("record_lists", _JSON, "A list of record lists to concatenate.")],
        [_port("records", _RECORDS, "The merged record list.")],
        [_param("dedup_flag", "boolean", False, choices=[True, False])],
    ),
]
