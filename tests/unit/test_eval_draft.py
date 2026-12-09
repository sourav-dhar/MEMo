import json

from memo.clients import FakeClient
from memo.eval.draft import (
    gold_is_minimal,
    near_duplicate,
    ngram_leak,
    parse_items,
    verify_unanswerable,
)


def test_gold_is_minimal_rejects_long_or_empty_answers():
    assert gold_is_minimal("Harvey C. Jones")
    assert gold_is_minimal("About 40% cheaper to run than Opus 5")
    assert not gold_is_minimal("")
    assert not gold_is_minimal(
        "Harvey C. Jones, a former CEO and executive chairman of Synopsys, appointed Nov 12"
    )


def test_ngram_leak_flags_six_consecutive_shared_words_only():
    docs = ["Nvidia named Harvey C. Jones as its first board chair on 12 November 2026."]
    assert ngram_leak("Who did Nvidia name as its first board chair on 12 November?", docs)
    assert not ngram_leak("Who chairs the board of that chipmaker now?", docs)


def test_near_duplicate_uses_token_overlap_against_training_questions():
    train = [{"what", "did", "nvidia", "name", "its", "first", "board", "chair"}]
    assert near_duplicate("What did Nvidia name its first board chair?", train)
    assert not near_duplicate("Who is the chair of the Nvidia board?", train)


def test_parse_items_tolerates_fences_and_skips_malformed_entries():
    raw = '```json\n{"items": [{"question": "Q1?", "answer": "A1"}, {"question": "no answer"}, "junk"]}\n```'
    assert parse_items(raw) == [{"question": "Q1?", "answer": "A1"}]
    assert parse_items("not json") == []


def test_verify_unanswerable_keeps_only_questions_the_corpus_cannot_answer():
    keep = FakeClient([json.dumps({"answerable_from_docs": False, "reason": "no doc says"})])
    drop = FakeClient(
        [json.dumps({"answerable_from_docs": True, "reason": "doc 2 says a search began"})]
    )
    assert verify_unanswerable(keep, "Who got the job?", "some docs") is True
    assert verify_unanswerable(drop, "Who got the job?", "some docs") is False


def test_verify_unanswerable_fails_closed_on_an_unparseable_verdict():
    """If the verifier's answer cannot be read, the question must NOT be kept."""
    assert verify_unanswerable(FakeClient(["???"]), "Q?", "docs") is False
