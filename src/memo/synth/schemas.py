"""QA pair schema and the tolerant JSON parser every step shares."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["direct", "indirect", "merged", "entity", "cross"]


@dataclass
class QAPair:
    question: str
    answer: str
    kind: Kind

    def to_dict(self) -> dict:
        return {"question": self.question, "answer": self.answer, "kind": self.kind}


def _salvage_objects(text: str) -> list:
    """Decode complete JSON objects from a (possibly truncated) array, in order."""
    decoder = json.JSONDecoder()
    i = text.find("[") + 1
    out: list = []
    while i < len(text):
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        if i >= len(text) or text[i] != "{":
            break
        try:
            obj, i = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            break
        out.append(obj)
    return out


def parse_qa_json(text: str, allowed_kinds: set[str]) -> list[QAPair]:
    """Parse a generator response into QA pairs.

    Tolerates markdown code fences and prose around the array; skips any
    item missing a field or carrying an unknown kind; returns [] when no
    JSON array can be found at all. Never raises.
    """
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.S)
    if fence:
        candidate = fence.group(1).strip()
    if not candidate.startswith("["):
        start, end = candidate.find("["), candidate.rfind("]")
        if start == -1:
            return []
        # a truncated reply has no closing "]": keep the tail for salvage
        candidate = candidate[start : end + 1] if end > start else candidate[start:]
    try:
        items = json.loads(candidate)
    except json.JSONDecodeError:
        items = _salvage_objects(candidate)  # truncated reply: keep what is complete
    if not isinstance(items, list):
        return []

    pairs = []
    for item in items:
        if not isinstance(item, dict):
            continue
        question = item.get("question")
        answer = item.get("answer")
        kind = item.get("kind")
        if not question or not answer or kind not in allowed_kinds:
            continue
        pairs.append(QAPair(question=str(question).strip(), answer=str(answer).strip(), kind=kind))
    return pairs
