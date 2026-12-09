"""Independent model review of drafted eval items (stand-in for a human reviewer).

Two reviewers from families other than the drafter judge every item *blind*: they see only the
question, the proposed answer and the documents - never the drafter's notes or the other reviewer.
Items are auto-resolved only when both agree; everything else goes to adjudication."""

from __future__ import annotations

import json

from memo.clients import Chat

VERDICTS = {"ok", "fix", "reject"}
REVIEW_TOKENS = 6000  # thinking models spend part of this before they write the JSON

ANSWERABLE_TEMPLATE = """You are a meticulous reviewer of a question-answering test set built from news documents.

QUESTION: {question}
PROPOSED ANSWER: {answer}

SOURCE DOCUMENTS:
{docs}

Check the item against the documents only (not outside knowledge):
1. SUPPORTED - is the proposed answer fully supported by the documents (not merely plausible)?
2. UNAMBIGUOUS - is the question self-contained, and could a reasonable reader give a *different*
   answer that the documents also support?
3. MINIMAL - does the answer contain exactly what the question asks, no more and no less?
4. WORDING - does the question avoid giving the answer away?{two_hop}

Verdict: "ok" if all checks pass; "fix" if a small edit to the question or answer would make it sound
(give the edit); "reject" if the item is wrong, unsupported, or cannot be repaired.
Reply with ONLY JSON:
{{"verdict": "ok" | "fix" | "reject", "issues": ["..."], "suggested_question": null | "...", "suggested_answer": null | "..."}}"""

TWO_HOP_CHECK = "\n5. NEEDS BOTH - does answering require a fact from BOTH documents, so neither alone suffices?"

UNANSWERABLE_TEMPLATE = """You are a meticulous reviewer of a question-answering test set. The question below is
supposed to be UNANSWERABLE from the documents.

QUESTION: {question}

DOCUMENTS:
{docs}

Verdict "ok" only if NO document answers the question, implies the answer, or settles it - including a
supported negative answer (e.g. "no appointment has been made yet", "the motion is still pending").
Verdict "reject" if any document supports an answer or a negative answer (quote it in "issues").
Verdict "fix" if the question is ill-formed, leading, or ambiguous but could be repaired (give the edit).
Reply with ONLY JSON:
{{"verdict": "ok" | "fix" | "reject", "issues": ["..."], "suggested_question": null | "...", "suggested_answer": null}}"""


def answerable_prompt(question: str, answer: str, hops: int, docs_text: str) -> str:
    return ANSWERABLE_TEMPLATE.format(
        question=question,
        answer=answer,
        docs=docs_text,
        two_hop=TWO_HOP_CHECK if hops >= 2 else "",
    )


def unanswerable_prompt(question: str, docs_text: str) -> str:
    return UNANSWERABLE_TEMPLATE.format(question=question, docs=docs_text)


def parse_review(raw: str) -> dict:
    """A reviewer's JSON verdict. Anything unusable is 'review_error' - never silently 'ok'."""
    error = {
        "verdict": "review_error",
        "issues": [],
        "suggested_question": None,
        "suggested_answer": None,
    }
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return error
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return error
    verdict = str(data.get("verdict", "")).strip().lower() if isinstance(data, dict) else ""
    if verdict not in VERDICTS:
        return error
    issues = data.get("issues")
    return {
        "verdict": verdict,
        "issues": [str(i) for i in issues] if isinstance(issues, list) else [],
        "suggested_question": data.get("suggested_question") or None,
        "suggested_answer": data.get("suggested_answer") or None,
    }


def combine(a: str, b: str) -> str:
    """accepted / rejected only on full agreement; every other pair (including any error or two
    different 'fix'es) goes to adjudication."""
    if a == b == "ok":
        return "accepted"
    if a == b == "reject":
        return "rejected"
    return "adjudicate"


def _review(client: Chat, prompt: str) -> dict:
    # a different temperature on the retry so a cached unreadable reply is not simply replayed
    result = {"verdict": "review_error"}
    for temperature in (0.0, 0.3):
        raw = client.complete(
            [{"role": "user", "content": prompt}], temperature=temperature, max_tokens=REVIEW_TOKENS
        )
        result = parse_review(raw)
        if result["verdict"] != "review_error":
            return result
    return result


def review_answerable(client: Chat, question: str, answer: str, hops: int, docs_text: str) -> dict:
    return _review(client, answerable_prompt(question, answer, hops, docs_text))


def review_unanswerable(client: Chat, question: str, docs_text: str) -> dict:
    return _review(client, unanswerable_prompt(question, docs_text))
