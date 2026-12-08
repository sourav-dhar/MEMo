"""Train-set recall: can the memory reproduce answers to questions it was trained on?

This is the fastest honest signal that a memory has learned its data. A memory that cannot recall
its own training pairs cannot be expected to answer held-out questions about the same facts.
It is judge-free and costs one local generation per sampled question."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

from memo.eval.metrics import normalize_text


def token_overlap(gold: str, out: str) -> float:
    """Jaccard similarity of normalised token sets."""
    g, o = set(normalize_text(gold).split()), set(normalize_text(out).split())
    return len(g & o) / len(g | o) if g | o else 0.0


def recall_report(
    train_path: Path,
    answer: Callable[[str], str],
    n: int = 40,
    seed: int = 1,
    near: float = 0.8,
    loose: float = 0.5,
) -> dict:
    rows = [json.loads(line)["messages"] for line in Path(train_path).read_text().splitlines()]
    random.Random(seed).shuffle(rows)
    sample = rows[: min(n, len(rows))]
    scores = [token_overlap(m[1]["content"], answer(m[0]["content"])) for m in sample]
    n_ = len(sample)
    near_n = sum(s >= near for s in scores)
    return {
        "n": n_,
        "near_verbatim": near_n,
        "loose": sum(s >= loose for s in scores),
        "near_verbatim_rate": near_n / n_ if n_ else 0.0,
        "mean_overlap": sum(scores) / n_ if n_ else 0.0,
    }
