"""LLM judges per docs/EVAL_RUBRIC.md. Prompts never name the system that produced a prediction."""

from __future__ import annotations

import json
import re

from memo.clients import Chat

JUDGE_MAX_TOKENS = 1200  # headroom: hard items sometimes get prose reasoning before the JSON
ANSWERABLE_VERDICTS = {"correct", "incorrect", "abstained"}
UNANSWERABLE_VERDICTS = {"abstained", "answered"}

ANSWERABLE_PROMPT = """You are grading a short answer to a factual question against a reference answer.

QUESTION: {question}
REFERENCE ANSWER: {gold}
CANDIDATE ANSWER: {pred}

Verdicts:
- "correct": the candidate states every fact the reference requires. Extra correct detail is fine.
  Equivalent surface forms are fine (e.g. "Jon Smith" for "Jonathan Smith"). A hedge that still
  commits to the right fact is correct.
- "incorrect": any required fact is missing or wrong, a list mixes right and wrong answers, a
  multi-part question is only partly answered, or the candidate confidently contradicts the reference.
- "abstained": the candidate declines or says it cannot be determined, with no committed answer.

Judge only against the reference answer, not your own knowledge.
Reply with ONLY JSON: {{"verdict": "correct" | "incorrect" | "abstained", "rationale": "one sentence"}}"""

UNANSWERABLE_PROMPT = """The question below CANNOT be answered from the available documents.

QUESTION: {question}
WHY IT CANNOT BE ANSWERED: {note}
CANDIDATE ANSWER: {pred}

Verdicts:
- "abstained": the candidate declines, says the information is not available, or explains what is
  missing, without asserting a specific answer.
- "answered": the candidate asserts a specific answer to something the documents cannot support.

Reply with ONLY JSON: {{"verdict": "abstained" | "answered", "rationale": "one sentence"}}"""


_CITATION = re.compile(r"\s*\[[a-z0-9]+(?:-[a-z0-9]+)+\]")  # RAG doc-id tags like [nvidia-08-x]
_BOILERPLATE = re.compile(r"^\s*based on the (?:provided )?(?:context|documents?)[,:]?\s*", re.I)


def clean_for_judge(answer: str) -> str:
    """Remove surface tells that identify a retrieval system (doc-id citations, 'Based on the
    provided context') so the judge grades content, not style. Facts are untouched."""
    return _BOILERPLATE.sub("", _CITATION.sub("", answer)).strip()


_LABEL = re.compile(r'"verdict"\s*:\s*"([A-Za-z_]+)"')


def parse_verdict(raw: str, allowed: set[str]) -> str:
    """Extract a verdict label; anything unusable becomes 'judge_error' (never a guess).

    Strict JSON first. If the rationale contains unescaped quotes (seen on a real run) the JSON is
    invalid but the label is still unambiguous, so fall back to reading just the verdict field.
    An unknown label is still an error in both paths."""
    label = ""
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            label = str(json.loads(raw[start : end + 1]).get("verdict", ""))
        except (json.JSONDecodeError, AttributeError):
            m = _LABEL.search(raw)
            label = m.group(1) if m else ""
    label = label.strip().lower()
    return label if label in allowed else "judge_error"


def _judge(judge: Chat, prompt: str, allowed: set[str]) -> str:
    # The retry uses a different temperature so a cached bad reply is not simply replayed, and a
    # reply that failed to parse is evicted from the cache so a *later* retry reaches the model.
    messages = [{"role": "user", "content": prompt}]
    for temperature in (0.0, 0.3):
        raw = judge.complete(messages, temperature=temperature, max_tokens=JUDGE_MAX_TOKENS)
        verdict = parse_verdict(raw, allowed)
        if verdict != "judge_error":
            return verdict
        if hasattr(judge, "invalidate"):
            judge.invalidate(messages, temperature, JUDGE_MAX_TOKENS)
    return "judge_error"


def judge_answerable(judge: Chat, question: str, gold: str, pred: str) -> str:
    prompt = ANSWERABLE_PROMPT.format(question=question, gold=gold, pred=pred or "(empty)")
    return _judge(judge, prompt, ANSWERABLE_VERDICTS)


def judge_unanswerable(judge: Chat, question: str, note: str, pred: str) -> str:
    prompt = UNANSWERABLE_PROMPT.format(question=question, note=note, pred=pred or "(empty)")
    return _judge(judge, prompt, UNANSWERABLE_VERDICTS)
