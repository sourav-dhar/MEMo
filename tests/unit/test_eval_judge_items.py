import json

import pytest

from memo.clients import FakeClient
from memo.eval.bm25 import BM25
from memo.eval.items import load_items
from memo.eval.judge import judge_answerable, judge_unanswerable, parse_verdict


def write_eval(tmp_path):
    (tmp_path / "nvidia.json").write_text(
        json.dumps(
            {
                "answerable": [
                    {
                        "question": "Who chairs Nvidia?",
                        "answer": "Harvey C. Jones",
                        "hops": 1,
                        "docs": ["nvidia-08-x"],
                    },
                    {"question": "Two-hop?", "answer": "B", "hops": 2, "docs": ["a", "b"]},
                ],
                "unanswerable": [
                    {"question": "What is Huang's salary?", "why_unanswerable": "not in corpus"}
                ],
            }
        )
    )


def test_load_items_returns_stable_ids_and_kinds(tmp_path):
    write_eval(tmp_path)
    items = load_items(tmp_path)

    assert [i.kind for i in items] == ["answerable", "answerable", "unanswerable"]
    assert items[0].topic == "nvidia" and items[0].hops == 1 and items[1].hops == 2
    assert len({i.id for i in items}) == 3
    assert items == load_items(tmp_path), "ids must be deterministic across loads"
    assert items[2].gold == "" and items[2].note == "not in corpus"


def test_bm25_ranks_the_matching_doc_first():
    docs = {
        "a": "Nvidia named Harvey Jones as its first board chair after the CEO resigned.",
        "b": "Manchester United lost to Newcastle in the Premier League.",
        "c": "Qwen released a new open weights model in April.",
    }
    ranked = BM25(docs).top("who is the Nvidia board chair", k=2)
    assert ranked[0] == "a"
    assert "b" not in ranked, "documents sharing no query term must not be returned"


def test_bm25_empty_query_and_unknown_terms_do_not_crash():
    bm = BM25({"a": "alpha beta"})
    assert bm.top("", k=3) == []  # no query terms: nothing matches
    assert bm.top("zzzz qqqq", k=3) == []  # no term overlap: nothing is returned


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"verdict": "correct", "rationale": "x"}', "correct"),
        ('```json\n{"verdict": "Incorrect"}\n```', "incorrect"),
        ('Sure! {"verdict": "abstained"} done', "abstained"),
        ('{"verdict": "banana"}', "judge_error"),
        ("not json", "judge_error"),
        ("", "judge_error"),
    ],
)
def test_parse_verdict_is_tolerant_and_never_invents_a_label(raw, expected):
    assert parse_verdict(raw, {"correct", "incorrect", "abstained"}) == expected


def test_judge_prompt_is_blind_and_carries_the_rubric():
    fake = FakeClient(['{"verdict": "correct"}'])
    v = judge_answerable(fake, "Who chairs Nvidia?", "Harvey C. Jones", "It is Harvey Jones.")
    assert v == "correct"
    prompt = fake.calls[0]["messages"][-1]["content"]
    for must in [
        "Who chairs Nvidia?",
        "Harvey C. Jones",
        "It is Harvey Jones.",
        "abstained",
        "every fact",
    ]:
        assert must in prompt
    for leak in ["closed_book", "full_protocol", "memory_alone", "bm25", "system"]:
        assert leak not in prompt, f"judge prompt must not reveal the system ({leak})"


def test_unanswerable_judge_distinguishes_abstention_from_hallucination():
    fake = FakeClient(['{"verdict": "abstained"}', '{"verdict": "answered"}'])
    assert (
        judge_unanswerable(fake, "Salary?", "not in corpus", "I cannot determine that.")
        == "abstained"
    )
    assert judge_unanswerable(fake, "Salary?", "not in corpus", "It is $5 million.") == "answered"
    assert "not in corpus" in fake.calls[0]["messages"][-1]["content"]


def test_judge_error_is_retried_once_then_recorded_not_guessed():
    fake = FakeClient(["garbage", "still garbage"])
    assert judge_answerable(fake, "q", "g", "p") == "judge_error"
    assert len(fake.calls) == 2


# ---- found on the first real judge run: a reply with an unescaped quote in the rationale ----


def test_parse_verdict_recovers_the_label_from_json_with_a_broken_rationale():
    raw = '{"verdict": "correct", "rationale": "The candidate says "eight series" which matches."}'
    assert parse_verdict(raw, {"correct", "incorrect", "abstained"}) == "correct"


def test_parse_verdict_regex_fallback_still_refuses_unknown_labels():
    raw = '{"verdict": "maybe", "rationale": "has "quotes" inside"}'
    assert parse_verdict(raw, {"correct", "incorrect", "abstained"}) == "judge_error"


def test_judge_leaves_headroom_for_replies_that_reason_in_prose_before_the_verdict():
    """Sonnet 5.5 sometimes ignores 'ONLY JSON' on hard items and reasons first; 300 tokens
    truncated it before the verdict on a real run. Assert what is actually sent."""
    fake = FakeClient(['{"verdict": "correct"}'])
    judge_answerable(fake, "q", "g", "p")
    assert fake.calls[0]["max_tokens"] >= 1000
