import contextlib
import json

from memo.eval.items import EvalItem
from memo.eval.runner import audit_judgements, judge_all, run_predictions

ITEMS = [
    EvalItem(
        id=f"t:ans:{i}",
        topic="t",
        kind="answerable",
        question=f"Q{i}?",
        gold=f"G{i}",
        hops=1 + i % 2,
    )
    for i in range(6)
] + [EvalItem(id="t:una:0", topic="t", kind="unanswerable", question="Unknowable?", note="n/a")]


class EchoSystem:
    """Deterministic stand-in: answers 'G<i>' (right) for even items, 'wrong' for odd."""

    def __init__(self, name):
        self.name, self.calls = name, 0

    def answer(self, item):
        from memo.eval.systems import Prediction

        self.calls += 1
        right = item.gold if int(item.id.split(":")[-1]) % 2 == 0 else "wrong"
        return Prediction(right, exec_calls=1)


def test_predictions_are_written_per_system_and_resumable(tmp_path):
    a, b = EchoSystem("sys_a"), EchoSystem("sys_b")
    preds = run_predictions([a, b], ITEMS, tmp_path)

    assert set(preds) == {"sys_a", "sys_b"} and len(preds["sys_a"]) == len(ITEMS)
    assert (tmp_path / "predictions" / "sys_a.jsonl").exists()
    first_calls = a.calls

    a2 = EchoSystem("sys_a")
    again = run_predictions([a2], ITEMS, tmp_path)
    assert a2.calls == 0, "a finished system must replay from disk, not re-run"
    assert again["sys_a"].keys() == preds["sys_a"].keys() and first_calls == len(ITEMS)


def test_a_crash_midway_keeps_finished_items(tmp_path):
    class Flaky(EchoSystem):
        def answer(self, item):
            if item.id.endswith(":3"):
                raise RuntimeError("memory OOM")
            return super().answer(item)

    flaky = Flaky("sys_f")
    with contextlib.suppress(RuntimeError):
        run_predictions([flaky], ITEMS, tmp_path)
    saved = (tmp_path / "predictions" / "sys_f.jsonl").read_text().splitlines()
    assert len(saved) == 3  # items 0,1,2 survived; resume continues at 3

    healthy = EchoSystem("sys_f")
    run_predictions([healthy], ITEMS, tmp_path)
    assert healthy.calls == len(ITEMS) - 3


def _verdict_for(prompt: str) -> str:
    return '{"verdict": "answered"}' if "CANNOT be answered" in prompt else '{"verdict": "correct"}'


class PromptRecorder:
    def __init__(self):
        self.prompts = []

    def complete(self, messages, temperature, max_tokens=300):
        self.prompts.append(messages[-1]["content"])
        return _verdict_for(messages[-1]["content"])


def test_judging_is_blind_shuffled_and_resumable(tmp_path):
    preds = run_predictions([EchoSystem("sys_a"), EchoSystem("sys_b")], ITEMS, tmp_path)
    judge = PromptRecorder()
    verdicts = judge_all(preds, ITEMS, judge, tmp_path, workers=1, seed=7)

    assert len(verdicts) == 2 * len(ITEMS) and len(judge.prompts) == 2 * len(ITEMS)
    assert not any("sys_a" in p or "sys_b" in p for p in judge.prompts)
    # judged order must be shuffled across systems, not grouped by system
    order_keys = [
        json.loads(line)["system"]
        for line in (tmp_path / "verdicts.jsonl").read_text().splitlines()
    ]
    assert order_keys[:7] != ["sys_a"] * 7 and order_keys[:7] != ["sys_b"] * 7

    again = PromptRecorder()
    judge_all(preds, ITEMS, again, tmp_path, workers=1, seed=7)
    assert again.prompts == [], "verdicts already on disk must not be re-judged"


def test_audit_reports_agreement_between_two_judges(tmp_path):
    preds = run_predictions([EchoSystem("sys_a")], ITEMS, tmp_path)
    primary = judge_all(preds, ITEMS, PromptRecorder(), tmp_path, workers=1, seed=1)

    class Disagreeing:
        def complete(self, messages, temperature, max_tokens=300):
            p = messages[-1]["content"]
            return (
                '{"verdict": "answered"}'
                if "CANNOT be answered" in p
                else '{"verdict": "incorrect"}'
            )

    report = audit_judgements(preds, ITEMS, primary, Disagreeing(), tmp_path, n=4, seed=3)
    assert report["n"] == 4 and 0.0 <= report["agreement"] <= 1.0
    assert "kappa" in report and (tmp_path / "audit.jsonl").exists()


def test_judge_errors_are_retried_on_resume_not_remembered_forever(tmp_path):
    preds = run_predictions([EchoSystem("sys_a")], ITEMS[:2], tmp_path)

    class FailsOnce:
        def __init__(self):
            self.n = 0

        def complete(self, messages, temperature, max_tokens=300):
            self.n += 1
            return "garbage" if self.n <= 2 else '{"verdict": "correct"}'  # item 1 fails both tries

    first = judge_all(preds, ITEMS[:2], FailsOnce(), tmp_path, workers=1, seed=1)
    assert "judge_error" in first.values()

    healthy = PromptRecorder()
    second = judge_all(preds, ITEMS[:2], healthy, tmp_path, workers=1, seed=1)
    assert "judge_error" not in second.values()
    assert len(healthy.prompts) == 1, "only the errored item is re-judged, the good one is kept"
