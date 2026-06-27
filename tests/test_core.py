"""Offline tests for ftprep — deterministic, stdlib only, no network."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ftprep import (  # noqa: E402
    read_jsonl, load, write_jsonl,
    detect_format, to_chat, convert, validate_record,
    dedup, split, stats, filter_records, merge,
)


def test_detect_format():
    assert detect_format({"messages": [{"role": "user", "content": "hi"}]}) == "chat"
    assert detect_format({"prompt": "p", "completion": "c"}) == "completion"
    assert detect_format({"instruction": "do", "output": "done"}) == "instruction"
    assert detect_format({"instruction": "do", "response": "done"}) == "instruction"
    assert detect_format({"text": "raw"}) == "text"
    assert detect_format({"foo": "bar"}) == "unknown"
    assert detect_format("not a dict") == "unknown"


def test_to_chat_from_instruction():
    rec = {"system": "You help.", "instruction": "Add.", "input": "2+2", "output": "4"}
    msgs = to_chat(rec)["messages"]
    assert msgs[0] == {"role": "system", "content": "You help."}
    assert msgs[1] == {"role": "user", "content": "Add.\n\n2+2"}
    assert msgs[2] == {"role": "assistant", "content": "4"}


def test_to_chat_from_completion():
    chat = to_chat({"prompt": "Q", "completion": "A"})
    assert chat["messages"] == [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A"},
    ]


def test_to_chat_unknown_raises():
    raised = False
    try:
        to_chat({"foo": "bar"})
    except ValueError:
        raised = True
    assert raised


def test_convert_instruction_roundtrip():
    # instruction -> chat -> instruction preserves instruction + output + system
    rec = {"system": "sys", "instruction": "ins", "output": "out"}
    back = convert(convert(rec, "chat"), "instruction")
    assert back["instruction"] == "ins"
    assert back["output"] == "out"
    assert back["system"] == "sys"


def test_convert_completion_roundtrip():
    # completion -> chat -> completion preserves prompt + completion
    rec = {"prompt": "the prompt", "completion": "the completion"}
    back = convert(convert(rec, "chat"), "completion")
    assert back["prompt"] == "the prompt"
    assert back["completion"] == "the completion"


def test_convert_unknown_target_raises():
    raised = False
    try:
        convert({"prompt": "p", "completion": "c"}, "bogus")
    except ValueError:
        raised = True
    assert raised


def test_validate_empty_output():
    probs = validate_record({"instruction": "do it", "output": ""})
    assert any("output" in p for p in probs)


def test_validate_bad_role():
    rec = {"messages": [{"role": "robot", "content": "x"},
                        {"role": "assistant", "content": "y"}]}
    assert any("role" in p for p in validate_record(rec))


def test_validate_non_assistant_last():
    rec = {"messages": [{"role": "user", "content": "x"}]}
    assert any("assistant" in p for p in validate_record(rec))


def test_validate_clean_chat():
    rec = {"messages": [{"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello"}]}
    assert validate_record(rec) == []


def test_dedup_exact():
    out = dedup([{"a": 1}, {"a": 1}, {"a": 2}])
    assert out == [{"a": 1}, {"a": 2}]


def test_dedup_by_key():
    recs = [{"id": 1, "v": "x"}, {"id": 1, "v": "y"}, {"id": 2, "v": "z"}]
    out = dedup(recs, key="id")
    assert [r["id"] for r in out] == [1, 2]
    assert out[0]["v"] == "x"  # first occurrence wins


def test_split_deterministic_and_complete():
    recs = [{"i": i, "text": "sample number %d" % i} for i in range(300)]
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    a = split(recs, ratios)
    b = split(recs, ratios)
    # deterministic: same input twice -> identical bucket sizes
    assert {k: len(v) for k, v in a.items()} == {k: len(v) for k, v in b.items()}
    # every record assigned exactly once
    assert sum(len(v) for v in a.values()) == len(recs)
    # all buckets covered for a reasonably sized input
    assert all(len(v) > 0 for v in a.values())
    # the dominant ratio gets the most records
    assert len(a["train"]) > len(a["val"])


def test_split_omits_zero_ratio():
    buckets = split([{"i": i} for i in range(50)], {"train": 0.9, "val": 0.1, "test": 0.0})
    assert "test" not in buckets
    assert sum(len(v) for v in buckets.values()) == 50


def test_stats():
    recs = [
        {"messages": [{"role": "user", "content": "hello there"},
                      {"role": "assistant", "content": "hi"}]},
        {"instruction": "do", "output": "done"},
        {"instruction": "do", "output": "done"},  # exact duplicate
    ]
    s = stats(recs)
    assert s["records"] == 3
    assert s["formats"]["chat"] == 1
    assert s["formats"]["instruction"] == 2
    assert s["duplicates"] == 1
    assert s["roles"]["user"] >= 1 and s["roles"]["assistant"] >= 1
    assert s["tokens_p50"] <= s["tokens_p90"] <= s["tokens_max"]


def test_filter_min_max_chars():
    recs = [{"text": "short"},                                  # 5 chars
            {"text": "a much longer piece of text right here"},  # > 20
            {"text": ""}]                                        # empty
    assert filter_records(recs, min_chars=10) == \
        [{"text": "a much longer piece of text right here"}]
    kept = filter_records(recs, max_chars=10)
    assert {"text": "short"} in kept
    assert {"text": ""} not in kept  # dropped by drop_empty


def test_filter_require_fields():
    recs = [{"text": "hi", "lang": "en"}, {"text": "yo"}]
    assert filter_records(recs, require_fields=["lang"]) == [{"text": "hi", "lang": "en"}]


def test_merge():
    a = [{"i": 1}, {"i": 2}]
    b = [{"i": 2}, {"i": 3}]
    assert len(merge([a, b])) == 4
    assert len(merge([a, b], dedup_flag=True)) == 3


def test_io_roundtrip():
    recs = [{"a": 1, "msg": "héllo"}, {"b": 2}]
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    try:
        assert write_jsonl(path, recs) == 2
        assert load(path) == recs
        rows = list(read_jsonl(path))
        assert rows[0][0] == 1 and rows[0][2] is None  # lineno + no error
    finally:
        os.unlink(path)


def test_io_bad_json_and_blank_lines():
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write('{"ok": 1}\n')
        f.write('not json\n')
        f.write('\n')            # blank line is skipped
        f.write('{"ok": 2}\n')
    try:
        rows = list(read_jsonl(path))
        assert len(rows) == 3  # blank skipped, bad line still reported
        assert len([r for r in rows if r[2] is not None]) == 1
        assert load(path) == [{"ok": 1}, {"ok": 2}]
    finally:
        os.unlink(path)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
