"""ftprep — prepare JSONL datasets for LLM fine-tuning / LoRA.

Stdlib only. Convert between the three common training record shapes —
*chat* (OpenAI ``messages``), *instruction* (Alpaca), *completion* (legacy
prompt/completion) — then dedup, split, validate, filter, merge, and get token
stats. Everything is deterministic: no randomness, no network, no deps.
"""

from .io import read_jsonl, load, write_jsonl
from .formats import (
    detect_format, to_chat, from_chat_to_instruction, from_chat_to_completion,
    convert, validate_record,
)
from .ops import text_of, dedup, split, stats, filter_records, merge

__all__ = [
    "read_jsonl", "load", "write_jsonl",
    "detect_format", "to_chat", "from_chat_to_instruction",
    "from_chat_to_completion", "convert", "validate_record",
    "text_of", "dedup", "split", "stats", "filter_records", "merge",
]
__version__ = "0.1.0"
