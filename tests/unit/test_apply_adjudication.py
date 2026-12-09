import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "apply_adjudication", Path("scripts/apply_adjudication.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

ENTRIES = {
    "answerable": [
        {
            "question": "Q1?",
            "answer": "A1 and a title",
            "hops": 2,
            "docs": ["x-alpha", "x-beta"],
            "context": "c",
        },
        {"question": "Q2?", "answer": "A2", "hops": 1, "docs": ["x-gamma"], "context": "c"},
        {"question": "Q3?", "answer": "A3", "hops": 1, "docs": ["x-delta"], "context": "c"},
    ],
    "unanswerable": [
        {"question": "U1?", "why_unanswerable": "w"},
        {"question": "U2?", "why_unanswerable": "w"},
    ],
}
ORIG = {"id1": "Q1?", "id2": "Q2?", "id3": "Q3?", "idu1": "U1?", "idu2": "U2?"}


def run(rulings):
    return mod.apply_rulings(ENTRIES, rulings, ORIG)


def test_edit_changes_only_the_named_fields():
    new, log = run({"id1": {"do": "edit", "a": "A1", "why": "w"}})
    first = new["answerable"][0]
    assert first["answer"] == "A1" and first["question"] == "Q1?" and first["hops"] == 2
    assert log[0]["before"]["answer"] == "A1 and a title" and log[0]["after"]["answer"] == "A1"


def test_demote_makes_it_one_hop_with_a_single_document():
    new, _ = run({"id1": {"do": "demote", "q": "Q1b?", "keep_doc": "beta", "why": "w"}})
    first = new["answerable"][0]
    assert first["hops"] == 1 and first["docs"] == ["x-beta"] and first["question"] == "Q1b?"


def test_demote_with_an_ambiguous_doc_match_fails_loudly():
    import pytest

    with pytest.raises(AssertionError):
        run({"id1": {"do": "demote", "keep_doc": "x-", "why": "w"}})


def test_drop_removes_the_item_from_the_right_list_and_keeps_the_rest():
    new, log = run({"id2": {"do": "drop", "why": "w"}, "idu1": {"do": "drop", "why": "w"}})
    assert [e["question"] for e in new["answerable"]] == ["Q1?", "Q3?"]
    assert [e["question"] for e in new["unanswerable"]] == ["U2?"]
    assert {c["do"] for c in log} == {"drop"} and all(c["after"] is None for c in log)


def test_keep_and_unruled_items_are_untouched_and_unlogged():
    new, log = run({"id1": {"do": "keep", "why": "w"}})
    assert new == ENTRIES and log == []


def test_applying_twice_is_a_no_op_once_questions_have_changed():
    rulings = {"id1": {"do": "edit", "q": "Q1 new?", "why": "w"}}
    once, _ = run(rulings)
    again, log = mod.apply_rulings(once, rulings, ORIG)
    assert again == once and log == []


def test_answer_only_edit_applied_twice_is_not_logged_the_second_time():
    rulings = {"id1": {"do": "edit", "a": "A1", "why": "w"}}
    once, log1 = run(rulings)
    again, log2 = mod.apply_rulings(once, rulings, ORIG)
    assert len(log1) == 1 and log2 == [] and again == once
