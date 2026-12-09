import json

import pytest

from memo.clients import FakeClient
from memo.eval.review import (
    answerable_prompt,
    combine,
    parse_review,
    review_answerable,
    review_unanswerable,
    unanswerable_prompt,
)


def test_parse_review_reads_a_clean_verdict_with_its_evidence():
    raw = json.dumps(
        {
            "verdict": "fix",
            "issues": ["answer too broad"],
            "suggested_question": None,
            "suggested_answer": "20 May 2026",
        }
    )
    r = parse_review(raw)
    assert r["verdict"] == "fix" and r["issues"] == ["answer too broad"]
    assert r["suggested_answer"] == "20 May 2026"


@pytest.mark.parametrize(
    "raw", ["", "no json", '{"verdict": "maybe"}', "{broken", '{"issues": []}']
)
def test_unparseable_or_unknown_verdicts_become_review_error_never_ok(raw):
    assert parse_review(raw)["verdict"] == "review_error"


def test_parse_review_accepts_fenced_json():
    assert parse_review('```json\n{"verdict": "ok", "issues": []}\n```')["verdict"] == "ok"


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("ok", "ok", "accepted"),
        ("reject", "reject", "rejected"),
        ("ok", "fix", "adjudicate"),
        ("fix", "ok", "adjudicate"),
        ("ok", "reject", "adjudicate"),
        ("fix", "fix", "adjudicate"),  # two fixes may disagree on the fix
        ("fix", "reject", "adjudicate"),
        ("review_error", "ok", "adjudicate"),  # an error can never be auto-accepted
        ("ok", "review_error", "adjudicate"),
        ("review_error", "review_error", "adjudicate"),
    ],
)
def test_two_reviewers_auto_resolve_only_when_they_fully_agree(a, b, expected):
    assert combine(a, b) == expected


def test_answerable_prompt_shows_question_answer_and_documents_only():
    p = answerable_prompt(
        "Who chairs Nvidia?", "Harvey C. Jones", 2, "[doc-a]\ntext A\n\n[doc-b]\ntext B"
    )
    for must in ["Who chairs Nvidia?", "Harvey C. Jones", "text A", "text B", "BOTH documents"]:
        assert must in p
    for leak in ["Sonnet", "drafted", "generator", "context:"]:
        assert leak not in p, f"reviewer prompt must not carry drafting metadata ({leak})"


def test_one_hop_prompt_does_not_ask_about_needing_two_documents():
    assert "BOTH documents" not in answerable_prompt("Q?", "A", 1, "[doc]\ntext")


def test_unanswerable_prompt_asks_about_supported_negatives():
    p = unanswerable_prompt("Who got the job?", "[doc]\nA search began.")
    assert "negative" in p.lower() and "Who got the job?" in p


def test_review_retries_once_after_an_unreadable_reply_then_records_error():
    fake = FakeClient(["???", "still ???"])
    assert review_answerable(fake, "Q?", "A", 1, "[d]\nx")["verdict"] == "review_error"
    assert len(fake.calls) == 2 and fake.calls[0]["temperature"] != fake.calls[1]["temperature"]


def test_review_unanswerable_returns_the_models_verdict():
    fake = FakeClient([json.dumps({"verdict": "reject", "issues": ["doc 2 says a search began"]})])
    r = review_unanswerable(fake, "Who got the job?", "[d]\nsearch began")
    assert r["verdict"] == "reject" and "search began" in r["issues"][0]
