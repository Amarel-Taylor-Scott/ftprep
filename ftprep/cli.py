"""``ftprep`` CLI — prep JSONL fine-tuning datasets from the shell.

    ftprep validate data.jsonl
    ftprep stats data.jsonl --json
    ftprep convert alpaca.jsonl --to chat -o chat.jsonl
    ftprep dedup data.jsonl -o clean.jsonl
    ftprep split data.jsonl -o out/ --train 0.8 --val 0.1 --test 0.1
    ftprep filter data.jsonl -o keep.jsonl --min-chars 20
    ftprep merge a.jsonl b.jsonl -o all.jsonl --dedup
"""

from __future__ import annotations

import argparse
import json
import os

from .io import read_jsonl, load, write_jsonl
from .formats import validate_record, convert
from .ops import dedup, split, stats, filter_records, merge


def cmd_validate(args) -> int:
    valid = invalid = 0
    problems = []
    for lineno, obj, err in read_jsonl(args.file):
        if err is not None:
            invalid += 1
            problems.append("line %d: invalid JSON: %s" % (lineno, err))
            continue
        probs = validate_record(obj)
        if probs:
            invalid += 1
            problems.extend("line %d: %s" % (lineno, p) for p in probs)
        else:
            valid += 1
    print("%d valid, %d invalid" % (valid, invalid))
    for p in problems[:10]:  # show only the first handful
        print("  " + p)
    return 1 if invalid else 0


def cmd_stats(args) -> int:
    s = stats(load(args.file))
    if args.json:
        print(json.dumps(s, ensure_ascii=False, indent=2))
        return 0
    print("records:    %d" % s["records"])
    print("duplicates: %d" % s["duplicates"])
    print("formats:")
    for k, v in sorted(s["formats"].items()):
        print("  %-12s %d" % (k, v))
    print("roles:")
    for k, v in sorted(s["roles"].items()):
        print("  %-12s %d" % (k, v))
    print("tokens:     total=%d avg=%s p50=%d p90=%d max=%d" % (
        s["tokens_total"], s["tokens_avg"], s["tokens_p50"],
        s["tokens_p90"], s["tokens_max"]))
    return 0


def cmd_convert(args) -> int:
    out, skipped = [], 0
    for rec in load(args.file):
        try:
            out.append(convert(rec, args.to, fmt=args.from_fmt))
        except ValueError:
            skipped += 1  # unrecognized records are dropped, not fatal
    n = write_jsonl(args.out, out)
    print("converted %d records%s" % (n, (" (%d skipped)" % skipped) if skipped else ""))
    return 0


def cmd_dedup(args) -> int:
    records = load(args.file)
    kept = dedup(records, key=args.key)
    write_jsonl(args.out, kept)
    print("kept %d of %d" % (len(kept), len(records)))
    return 0


def cmd_split(args) -> int:
    records = load(args.file)
    buckets = split(records, {"train": args.train, "val": args.val, "test": args.test},
                    key=args.key)
    os.makedirs(args.out, exist_ok=True)
    for name, recs in buckets.items():
        write_jsonl(os.path.join(args.out, name + ".jsonl"), recs)
        print("%s: %d" % (name, len(recs)))
    return 0


def cmd_filter(args) -> int:
    records = load(args.file)
    kept = filter_records(records, min_chars=args.min_chars, max_chars=args.max_chars,
                          require_fields=args.require)
    write_jsonl(args.out, kept)
    print("kept %d of %d" % (len(kept), len(records)))
    return 0


def cmd_merge(args) -> int:
    combined = merge(args.files, dedup_flag=args.dedup)
    n = write_jsonl(args.out, combined)
    print("merged %d records from %d files" % (n, len(args.files)))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="ftprep",
        description="Prep JSONL fine-tuning / LoRA datasets (stdlib only).",
    )
    sub = p.add_subparsers(dest="cmd")

    sp = sub.add_parser("validate", help="check records and report problems")
    sp.add_argument("file", help="input .jsonl ('-' for stdin)")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("stats", help="summarize a dataset")
    sp.add_argument("file", help="input .jsonl ('-' for stdin)")
    sp.add_argument("--json", action="store_true", help="emit JSON instead of text")
    sp.set_defaults(func=cmd_stats)

    sp = sub.add_parser("convert", help="convert records between shapes")
    sp.add_argument("file", help="input .jsonl ('-' for stdin)")
    sp.add_argument("--to", required=True, choices=["chat", "instruction", "completion"])
    sp.add_argument("--from", dest="from_fmt", default=None,
                    choices=["chat", "instruction", "completion", "text"],
                    help="force the source format (default: auto-detect)")
    sp.add_argument("-o", "--out", required=True, help="output .jsonl ('-' for stdout)")
    sp.set_defaults(func=cmd_convert)

    sp = sub.add_parser("dedup", help="drop duplicate records")
    sp.add_argument("file", help="input .jsonl ('-' for stdin)")
    sp.add_argument("-o", "--out", required=True, help="output .jsonl ('-' for stdout)")
    sp.add_argument("--key", default=None, help="dedup on rec[KEY] instead of whole record")
    sp.set_defaults(func=cmd_dedup)

    sp = sub.add_parser("split", help="split into train/val/test")
    sp.add_argument("file", help="input .jsonl ('-' for stdin)")
    sp.add_argument("-o", "--out", required=True, help="output directory")
    sp.add_argument("--train", type=float, default=0.8)
    sp.add_argument("--val", type=float, default=0.1)
    sp.add_argument("--test", type=float, default=0.1)
    sp.add_argument("--key", default=None, help="hash rec[KEY] instead of whole record")
    sp.set_defaults(func=cmd_split)

    sp = sub.add_parser("filter", help="keep records matching constraints")
    sp.add_argument("file", help="input .jsonl ('-' for stdin)")
    sp.add_argument("-o", "--out", required=True, help="output .jsonl ('-' for stdout)")
    sp.add_argument("--min-chars", type=int, default=0, dest="min_chars")
    sp.add_argument("--max-chars", type=int, default=None, dest="max_chars")
    sp.add_argument("--require", nargs="*", default=None,
                    metavar="FIELD", help="fields that must be present")
    sp.set_defaults(func=cmd_filter)

    sp = sub.add_parser("merge", help="concatenate multiple files")
    sp.add_argument("files", nargs="+", help="input .jsonl files")
    sp.add_argument("-o", "--out", required=True, help="output .jsonl ('-' for stdout)")
    sp.add_argument("--dedup", action="store_true", help="dedup the merged result")
    sp.set_defaults(func=cmd_merge)

    args = p.parse_args(argv)
    if not getattr(args, "cmd", None):
        p.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
