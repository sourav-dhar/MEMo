"""Validators and parsers for drafting eval questions (used by scripts/draft_eval.py).

Every draft is checked mechanically before a human sees it: minimal gold, no wording copied from
the documents, no near-copy of any training question, and - for unanswerable items - a fail-closed
check that no document answers or contradicts the question."""

from __future__ import annotations

import json
import re

from memo.clients import Chat
from memo.eval.metrics import normalize_text

MAX_GOLD_WORDS = 12


def gold_is_minimal(gold: str, max_words: int = MAX_GOLD_WORDS) -> bool:
    n = len(gold.split())
    return 0 < n <= max_words


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def ngram_leak(question: str, texts: list[str], n: int = 6) -> bool:
    """True when n consecutive question words appear verbatim in any text."""
    qw = _words(question)
    haystacks = [" " + " ".join(_words(t)) + " " for t in texts]
    return any(
        f" {' '.join(qw[i : i + n])} " in h
        for h in haystacks
        for i in range(max(0, len(qw) - n + 1))
    )


def near_duplicate(question: str, train_token_sets: list[set[str]], threshold: float = 0.8) -> bool:
    q = set(normalize_text(question).split())
    for t in train_token_sets:
        union = q | t
        if union and len(q & t) / len(union) >= threshold:
            return True
    return False


def parse_items(raw: str) -> list[dict]:
    """Items from a generator reply ({"items": [...]}); malformed entries are skipped, never raised."""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return []
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    return [i for i in items if isinstance(i, dict) and i.get("question") and i.get("answer")]


VERIFY_PROMPT = """You are checking whether a question can be answered from a set of news documents.

QUESTION: {question}

DOCUMENTS:
{docs}

Does ANY document answer this question, or directly state something that settles it - including a
supported negative answer such as "no appointment has been made yet" or "the motion is still pending"?
Reply with ONLY JSON: {{"answerable_from_docs": true | false, "reason": "one sentence"}}"""


def verify_unanswerable(judge: Chat, question: str, docs_text: str) -> bool:
    """True only if the verifier clearly says the documents cannot answer the question.
    Anything unreadable counts as 'answerable', so a doubtful question is dropped, not kept."""
    raw = judge.complete(
        [{"role": "user", "content": VERIFY_PROMPT.format(question=question, docs=docs_text)}],
        temperature=0.0,
        max_tokens=600,
    )
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return False
    try:
        return json.loads(raw[start : end + 1]).get("answerable_from_docs") is False
    except (json.JSONDecodeError, AttributeError):
        return False
