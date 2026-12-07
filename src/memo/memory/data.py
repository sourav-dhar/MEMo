"""Reflection pairs -> chat-format training JSONL, with eval exclusion
and answer-token-only label masking (paper §4.2)."""

from __future__ import annotations

import json
import re
from pathlib import Path


def _normalize(question: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()


def build_training_file(
    pairs_path: Path, out_path: Path, eval_questions: list[str]
) -> int:
    """Write chat-format JSONL; dedupe normalized questions; exclude any
    question whose normalized form appears in the eval set. Returns row count."""
    excluded = {_normalize(q) for q in eval_questions}
    seen: set[str] = set()
    count = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as out:
        for line in Path(pairs_path).read_text().splitlines():
            pair = json.loads(line)
            key = _normalize(pair["question"])
            if key in seen or key in excluded:
                continue
            seen.add(key)
            row = {
                "messages": [
                    {"role": "user", "content": pair["question"]},
                    {"role": "assistant", "content": pair["answer"]},
                ]
            }
            out.write(json.dumps(row) + "\n")
            count += 1
    return count


def mask_labels(input_ids: list[int], assistant_start: int) -> list[int]:
    """Labels for answer-token-only loss: -100 strictly before assistant_start."""
    return [-100] * assistant_start + list(input_ids[assistant_start:])
