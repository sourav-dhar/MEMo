"""Eval items from data/freshcorpus/eval/*.json."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalItem:
    id: str
    topic: str
    kind: str  # "answerable" | "unanswerable"
    question: str
    gold: str = ""  # empty for unanswerable
    hops: int = 1
    docs: tuple[str, ...] = ()  # source doc slugs (answerable only)
    note: str = ""  # why_unanswerable


def _id(topic: str, kind: str, question: str) -> str:
    return f"{topic}:{kind[:3]}:{hashlib.sha1(question.encode()).hexdigest()[:8]}"


def load_items(eval_dir: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for path in sorted(Path(eval_dir).glob("*.json")):
        topic = path.stem
        data = json.loads(path.read_text())
        for q in data.get("answerable", []):
            items.append(
                EvalItem(
                    id=_id(topic, "answerable", q["question"]),
                    topic=topic,
                    kind="answerable",
                    question=q["question"],
                    gold=q["answer"],
                    hops=int(q.get("hops", 1)),
                    docs=tuple(q.get("docs", [])),
                )
            )
        for q in data.get("unanswerable", []):
            items.append(
                EvalItem(
                    id=_id(topic, "unanswerable", q["question"]),
                    topic=topic,
                    kind="unanswerable",
                    question=q["question"],
                    note=q.get("why_unanswerable", ""),
                )
            )
    return items
