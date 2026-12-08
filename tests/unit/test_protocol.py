import json

import pytest

from memo.clients import FakeClient
from memo.executive.protocol import StreakTracker, best_candidate, run_protocol

Q = "Who is Linda to Earl?"


def j(**kw):
    return json.dumps(kw)


def stage(turns, n):
    return [t for t in turns if t.stage == n]


def memory_turns(transcript, n):
    return [t for t in transcript.turns if t.stage == n and t.speaker == "memory"]


def test_stage1_decomposes_and_grounds():
    exe = FakeClient(
        [
            j(sub_questions=["Who is Earl?", "Who is Linda?"]),
            j(candidates=[], entity=None, next_question=None),
            "Linda is Earl's wife.",
        ]
    )
    mem = FakeClient(["Earl is a retired machinist.", "Linda is Earl's wife."])
    t = run_protocol(exe, mem, Q)

    assert [m.text for m in memory_turns(t, 1)] == [
        "Earl is a retired machinist.",
        "Linda is Earl's wife.",
    ]
    # grounding answers are given to the stage-2 executive prompt
    assert "retired machinist" in exe.calls[1]["messages"][-1]["content"]
    assert t.answer == "Linda is Earl's wife."


def test_stage2_no_candidates_skips_to_synthesis():
    exe = FakeClient(
        [
            j(sub_questions=["Who is Earl?"]),
            j(candidates=[], entity=None, next_question=None),
            "I could not determine that.",
        ]
    )
    mem = FakeClient(["Earl is a retired machinist."])
    t = run_protocol(exe, mem, Q)

    assert stage(t.turns, 3) == []
    assert len(exe.calls) == 3  # decompose, one entity turn, final synthesis
    assert t.entity is None


def test_stage2_pins_entity_within_budget():
    exe = FakeClient(
        [
            j(sub_questions=["Who cared for Earl?"]),
            j(
                candidates=["Linda", "Marge"],
                entity=None,
                next_question="Who nursed Earl at home?",
                about="Linda",
            ),
            j(candidates=["Linda"], entity="Linda", next_question=None),
            j(next_question="What is Linda's relation to Earl?", entity=None, done=False),
            j(next_question=None, entity=None, done=True),
            "Linda is Earl's wife.",
        ]
    )
    mem = FakeClient(["Someone named Linda.", "Linda did.", "Linda is Earl's wife."])
    t = run_protocol(exe, mem, Q)

    assert t.entity == "Linda" and t.confirmed is True
    assert len(memory_turns(t, 2)) == 1
    assert len(memory_turns(t, 3)) == 1
    assert t.answer == "Linda is Earl's wife."


def test_unanswered_streak_demotes_candidate():
    tracker = StreakTracker()
    tracker.update("Alice", answered=False)
    tracker.update("Alice", answered=False)
    tracker.update("Bob", answered=True)

    assert tracker.streak("Alice") == 2
    assert tracker.demote(["Alice", "Bob"]) == ["Bob", "Alice"]
    assert best_candidate(["Alice", "Bob"], tracker) == "Bob"

    tracker.update("Alice", answered=True)  # an answer resets the streak
    assert tracker.streak("Alice") == 0
    assert best_candidate(["Alice", "Bob"], tracker) == "Alice"
    assert best_candidate([], tracker) is None


def test_budget_exhausted_without_pin_falls_back_to_best_candidate():
    """Memory keeps refusing about A; after the 7-turn stage-2 budget the
    fallback picks B (A is demoted) and marks it unconfirmed."""
    exe = FakeClient(
        {
            "[[STAGE1]]": j(sub_questions=["q?"]),
            "[[STAGE2]]": j(
                candidates=["A", "B"], entity=None, next_question="about A?", about="A"
            ),
            "[[STAGE3]]": j(next_question=None, entity=None, done=True),
            "[[FINAL]]": "best guess",
        }
    )
    mem = FakeClient({"?": "I don't know."})
    t = run_protocol(exe, mem, Q)

    assert len(memory_turns(t, 2)) == 7
    assert t.entity == "B" and t.confirmed is False


def test_stage3_pivot_overwrites_entity_and_unconfirms():
    exe = FakeClient(
        [
            j(sub_questions=["q"]),
            j(candidates=["Linda"], entity="Linda", next_question=None),
            j(next_question="check?", entity="Marge", done=False),  # pivot
            j(next_question=None, entity=None, done=True),
            "final",
        ]
    )
    mem = FakeClient(["g", "m"])
    t = run_protocol(exe, mem, Q)

    assert t.entity == "Marge" and t.confirmed is False


def test_empty_memory_answer_advances_not_crashes():
    exe = FakeClient(
        [
            j(sub_questions=["q"]),
            j(candidates=["A"], entity=None, next_question="about A?", about="A"),
            j(candidates=["A"], entity="A", next_question=None),
            j(next_question=None, entity=None, done=True),
            "still answers",
        ]
    )
    mem = FakeClient(["", ""])  # grounding empty, entity probe empty
    t = run_protocol(exe, mem, Q)

    assert t.answer == "still answers"
    assert [m.text for m in memory_turns(t, 1) + memory_turns(t, 2)] == ["", ""]


def test_budgets_respected_when_executive_never_stops():
    exe = FakeClient(
        {
            "[[STAGE1]]": j(sub_questions=["q?"]),
            "[[STAGE2]]": j(candidates=["A"], entity="A", next_question=None),
            "[[STAGE3]]": j(next_question="more?", entity=None, done=False),
            "[[FINAL]]": "done",
        }
    )
    mem = FakeClient({"?": "Some fact."})
    t = run_protocol(exe, mem, Q)

    assert len(memory_turns(t, 3)) == 8


def test_temperatures_follow_the_paper():
    exe = FakeClient(
        [
            j(sub_questions=["q"]),
            j(candidates=["X"], entity=None, next_question="about X?", about="X"),
            j(candidates=["X"], entity="X", next_question=None),
            j(next_question="more?", entity=None, done=False),
            j(next_question=None, entity=None, done=True),
            "final",
        ]
    )
    mem = FakeClient(["g", "s2", "s3"])
    run_protocol(exe, mem, Q)

    assert [c["temperature"] for c in exe.calls] == [0.4, 0.4, 0.4, 1.0, 1.0, 0.3]
    assert [c["temperature"] for c in mem.calls] == [0.1, 0.1, 0.3]


def test_malformed_decomposition_falls_back_to_the_question():
    exe = FakeClient(
        [
            "I think you should ask about Earl.",  # not JSON
            j(candidates=[], entity=None, next_question=None),
            "no idea",
        ]
    )
    mem = FakeClient(["something"])
    t = run_protocol(exe, mem, Q)

    assert mem.calls[0]["messages"][-1]["content"] == Q
    assert t.answer == "no idea"


# ---- review findings: untrusted executive output, unbounded fan-out, failing executive ----


class RaisingExecutive:
    """Mirrors the real client: an empty completion is a RuntimeError, not ''."""

    def __init__(self, exc):
        self.exc = exc

    def complete(self, messages, temperature, max_tokens=1024):
        raise self.exc


def test_unhashable_about_field_does_not_crash():
    exe = FakeClient(
        [
            j(sub_questions=["q?"]),
            '{"candidates": ["A"], "next_question": "about A?", "about": ["A"]}',
            j(candidates=["A"], entity="A", next_question=None),
            j(next_question=None, entity=None, done=True),
            "ok",
        ]
    )
    t = run_protocol(exe, FakeClient(["g", "m"]), Q)
    assert t.answer == "ok"


def test_stage1_fanout_is_capped():
    exe = FakeClient(
        [
            j(sub_questions=[f"q{i}?" for i in range(100)]),
            j(candidates=[], entity=None, next_question=None),
            "done",
        ]
    )
    mem = FakeClient({"?": "fact"})
    run_protocol(exe, mem, Q)
    assert len(mem.calls) <= 5


def test_long_memory_answers_are_truncated_in_executive_prompts():
    exe = FakeClient(
        [
            j(sub_questions=["q?"]),
            j(candidates=[], entity=None, next_question=None),
            "done",
        ]
    )
    run_protocol(exe, FakeClient(["x" * 50_000]), Q)
    assert all(len(c["messages"][-1]["content"]) < 5_000 for c in exe.calls)


def test_failing_executive_degrades_to_an_answer_not_a_crash():
    t = run_protocol(RaisingExecutive(RuntimeError("empty completion")), FakeClient({"?": "x"}), Q)
    assert "could not" in t.answer.lower()


def test_budget_exceeded_still_propagates_through_the_protocol():
    from memo.ledger import BudgetExceeded

    with pytest.raises(BudgetExceeded):
        run_protocol(RaisingExecutive(BudgetExceeded("cap")), FakeClient({"?": "x"}), Q)


# ---- re-review findings ----


def test_misconfigured_executive_crashes_instead_of_zeroing_scores():
    from memo.config import UnknownModelPrice

    with pytest.raises(UnknownModelPrice):
        run_protocol(RaisingExecutive(UnknownModelPrice("typo-model")), FakeClient({"?": "x"}), Q)
    with pytest.raises(PermissionError):  # stands in for an auth failure
        run_protocol(RaisingExecutive(PermissionError("bad key")), FakeClient({"?": "x"}), Q)


def test_degraded_executive_turns_are_counted_in_the_transcript():
    t = run_protocol(RaisingExecutive(RuntimeError("empty completion")), FakeClient({"?": "x"}), Q)
    assert t.degraded >= 2  # decomposition and final synthesis both fell back
