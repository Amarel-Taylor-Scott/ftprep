"""Read and write JSONL (one JSON record per line).

Tolerant on read — blank lines are skipped and a malformed line is surfaced as
an error rather than aborting the whole file — and minimal on write (one
compact UTF-8 record per line). ``"-"`` means stdin/stdout where it makes sense.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Iterator, List


def read_jsonl(path: str) -> Iterator[tuple]:
    """Yield ``(lineno, obj, error)`` for every non-blank line in *path*.

    ``lineno`` is 1-based. On a good line ``obj`` is the parsed value and
    ``error`` is ``None``; on bad JSON ``obj`` is ``None`` and ``error`` is the
    parser message. Whitespace-only lines are skipped silently. ``path`` may be
    ``"-"`` to read from stdin.
    """
    fh = sys.stdin if path == "-" else open(path, "r", encoding="utf-8")
    try:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue  # skip blank / whitespace-only lines
            try:
                yield lineno, json.loads(line), None
            except ValueError as err:  # JSONDecodeError is a ValueError
                yield lineno, None, str(err)
    finally:
        if fh is not sys.stdin:
            fh.close()


def load(path: str) -> List[Any]:
    """Return just the valid records from *path* (parse errors dropped)."""
    return [obj for _, obj, err in read_jsonl(path) if err is None]


def write_jsonl(path: str, records) -> int:
    """Write *records* to *path*, one JSON object per line; return the count.

    ``path`` may be ``"-"`` to write to stdout. Non-ASCII is preserved.
    """
    fh = sys.stdout if path == "-" else open(path, "w", encoding="utf-8")
    n = 0
    try:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False))
            fh.write("\n")
            n += 1
    finally:
        if fh is not sys.stdout:
            fh.close()
    return n
