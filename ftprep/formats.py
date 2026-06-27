"""Detect, convert, and validate the common fine-tuning record shapes.

Four input shapes are understood; everything is normalized through the
OpenAI-style *chat* shape:

* **chat**         ``{"messages": [{"role", "content"}, ...]}``
* **instruction**  ``{"instruction", "output"/"response", "input"?, "system"?}``  (Alpaca)
* **completion**   ``{"prompt", "completion"}``                                    (legacy OpenAI)
* **text**         ``{"text": "..."}``                                            (raw corpus)
"""

from __future__ import annotations

from typing import Any, List, Optional

# Roles a chat message is allowed to carry.
_ROLES = {"system", "user", "assistant", "tool"}


def detect_format(rec: Any) -> str:
    """Classify *rec* as ``chat|instruction|completion|text|unknown``."""
    if not isinstance(rec, dict):
        return "unknown"
    if isinstance(rec.get("messages"), list):
        return "chat"
    if "prompt" in rec and "completion" in rec:
        return "completion"
    if "instruction" in rec and ("output" in rec or "response" in rec):
        return "instruction"
    if "text" in rec:
        return "text"
    return "unknown"


def _assistant_value(rec: dict) -> Any:
    """The instruction-shape answer: ``output`` if present, else ``response``."""
    return rec["output"] if "output" in rec else rec.get("response", "")


def to_chat(rec: Any, fmt: Optional[str] = None) -> dict:
    """Return *rec* as a chat record ``{"messages": [...]}``.

    *fmt* forces the source interpretation; otherwise it is auto-detected.
    Raises ``ValueError`` for unrecognized records.
    """
    fmt = fmt or detect_format(rec)
    if fmt == "chat":
        return rec  # already chat-shaped — pass through unchanged
    if fmt == "instruction":
        messages = []
        if rec.get("system"):
            messages.append({"role": "system", "content": rec["system"]})
        user = rec.get("instruction", "")
        extra = rec.get("input") or rec.get("context")  # optional grounding
        if extra:
            user = user + "\n\n" + extra
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": _assistant_value(rec)})
        return {"messages": messages}
    if fmt == "completion":
        return {"messages": [
            {"role": "user", "content": rec.get("prompt", "")},
            {"role": "assistant", "content": rec.get("completion", "")},
        ]}
    if fmt == "text":
        return {"messages": [{"role": "user", "content": rec.get("text", "")}]}
    raise ValueError("cannot convert unrecognized record to chat")


def _last_content(messages, role: str) -> str:
    """Content of the last message with *role*, or ``""`` if none."""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == role:
            return msg.get("content", "")
    return ""


def from_chat_to_instruction(rec: Any) -> dict:
    """Collapse a chat record to instruction shape (last user / last assistant)."""
    messages = to_chat(rec).get("messages", [])
    out = {
        "instruction": _last_content(messages, "user"),
        "output": _last_content(messages, "assistant"),
    }
    system = _last_content(messages, "system")
    if system:
        out["system"] = system
    return out


def from_chat_to_completion(rec: Any) -> dict:
    """Collapse a chat record to ``{prompt, completion}`` shape.

    A system message, if present, is prepended to the prompt.
    """
    messages = to_chat(rec).get("messages", [])
    instruction = _last_content(messages, "user")
    system = _last_content(messages, "system")
    prompt = (system + "\n\n" + instruction) if system else instruction
    return {"prompt": prompt, "completion": _last_content(messages, "assistant")}


def convert(rec: Any, to: str, fmt: Optional[str] = None) -> dict:
    """Convert *rec* to the *to* shape (``chat|instruction|completion``).

    Non-chat targets route through ``to_chat`` first, so any source shape can
    reach any target. Raises ``ValueError`` on an unknown target.
    """
    if to == "chat":
        return to_chat(rec, fmt)
    chat = to_chat(rec, fmt)
    if to == "instruction":
        return from_chat_to_instruction(chat)
    if to == "completion":
        return from_chat_to_completion(chat)
    raise ValueError("unknown target format: %r" % (to,))


def validate_record(rec: Any) -> List[str]:
    """Return a list of problems with *rec*; an empty list means it is valid."""
    fmt = detect_format(rec)
    problems: List[str] = []

    if fmt == "chat":
        messages = rec.get("messages")
        if not messages:
            return ["empty messages"]
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                problems.append("message %d is not an object" % i)
                continue
            if msg.get("role") not in _ROLES:
                problems.append("message %d has bad role: %r" % (i, msg.get("role")))
            if "content" not in msg:
                problems.append("message %d missing content" % i)
        last = messages[-1]
        if isinstance(last, dict) and last.get("role") != "assistant":
            problems.append("last message should be assistant, got %r" % last.get("role"))

    elif fmt == "instruction":
        if not rec.get("instruction"):
            problems.append("empty instruction")
        if not (rec.get("output") or rec.get("response")):
            problems.append("empty output")

    elif fmt == "completion":
        if not rec.get("prompt"):
            problems.append("empty prompt")
        if not rec.get("completion"):
            problems.append("empty completion")

    elif fmt == "text":
        if not rec.get("text"):
            problems.append("empty text")

    else:
        problems.append("unrecognized format")

    return problems
