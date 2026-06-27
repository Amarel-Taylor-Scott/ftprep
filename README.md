# ftprep

> Get a messy pile of training records into the shape your fine-tuner wants —
> **convert between chat / instruction / completion, then dedup, split,
> validate, filter, and merge — deterministically, stdlib only.**

```bash
ftprep convert alpaca.jsonl --to chat -o chat.jsonl     # Alpaca → OpenAI messages
ftprep dedup chat.jsonl -o clean.jsonl                  # drop exact duplicates
ftprep split clean.jsonl -o out/ --train 0.9 --val 0.1  # → out/train.jsonl, out/val.jsonl
ftprep stats clean.jsonl                                # formats, roles, token spread
```

```python
from ftprep import convert, dedup, split

convert({"instruction": "Add", "input": "2+2", "output": "4"}, "chat")
# {'messages': [{'role': 'user', 'content': 'Add\n\n2+2'},
#               {'role': 'assistant', 'content': '4'}]}
```

No dependencies. No model call. No randomness — every split and dedup is a pure
function of the data, so the same input always gives the same output.

## The problem

Fine-tuning data shows up in three shapes and never the one your trainer wants:

| Shape | Looks like | Used by |
|---|---|---|
| **chat** | `{"messages": [{"role", "content"}, …]}` | OpenAI / most chat tuners |
| **instruction** | `{"instruction", "input"?, "output", "system"?}` | Alpaca, LoRA recipes |
| **completion** | `{"prompt", "completion"}` | legacy OpenAI, base-model SFT |

`ftprep` normalizes everything through the chat shape, so any source converts to
any target — and then handles the boring-but-critical cleanup steps (dedup,
deterministic train/val/test split, validation, length filtering, merging).

## CLI

```bash
ftprep validate FILE                       # "N valid, M invalid" + first problems (exit 1 if any)
ftprep stats FILE [--json]                 # records, formats, roles, duplicates, token p50/p90/max
ftprep convert FILE --to SHAPE [--from F] -o OUT   # SHAPE = chat|instruction|completion
ftprep dedup FILE -o OUT [--key K]         # drop repeats (whole record, or rec[K])
ftprep split FILE -o DIR [--train .8 --val .1 --test .1] [--key K]
ftprep filter FILE -o OUT [--min-chars N] [--max-chars N] [--require FIELD …]
ftprep merge A.jsonl B.jsonl … -o OUT [--dedup]
```

Every command reads JSONL (one record per line) and writes JSONL. `FILE` may be
`-` to read from stdin; `-o -` writes to stdout.

## Python API

```python
from ftprep import (
    detect_format, to_chat, convert, validate_record,   # formats
    dedup, split, stats, filter_records, merge, text_of, # ops
    read_jsonl, load, write_jsonl,                       # io
)

detect_format(rec)                # 'chat'|'instruction'|'completion'|'text'|'unknown'
to_chat(rec)                      # any shape → {'messages': [...]}
convert(rec, "completion")        # any shape → {'prompt', 'completion'}
validate_record(rec)              # list of problems; [] means valid

dedup(records, key="prompt")      # keep first; signature = SHA1 of rec or rec[key]
split(records, {"train": 0.8, "val": 0.1, "test": 0.1})   # deterministic buckets
stats(records)                    # counts + token figures (tokens ≈ len // 4)
filter_records(records, min_chars=20, require_fields=["output"])
```

## How the determinism works

Record identity and split assignment come from a SHA1 over canonical JSON
(`json.dumps(..., sort_keys=True)`), never from `random`:

- **dedup** hashes each record (or `rec[key]`) and keeps the first one seen.
- **split** hashes each record to a float in `[0, 1]` (first 8 hex of the SHA1
  over `0xffffffff`) and drops it in the bucket whose cumulative ratio span
  contains it. Same record → same bucket, on any machine, every run; counts
  always sum to the input size.

## Layout

```
ftprep/
  io.py        read_jsonl / load / write_jsonl
  formats.py   detect_format, to_chat, convert, validate_record
  ops.py       dedup, split, stats, filter_records, merge, text_of
  cli.py       the `ftprep` command
```

MIT. Stdlib only — no dependencies, no network, no API keys.
