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
    assert report["n"] == 4
    # exact, not a range: agreement must equal what the listed disagreements imply
    assert report["agreement"] == 1 - len(report["disagreements"]) / report["n"]
    # the second judge says "incorrect" for every answerable item and the first said "correct"
    assert all(
        d["audit"] == "incorrect" and d["primary"] == "correct" for d in report["disagreements"]
    )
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


# ---- second-opinion review findings ----

import pytest  # noqa: E402

from memo.clients import OpenAICompatClient  # noqa: E402
from memo.config import RoleConfig  # noqa: E402
from memo.ledger import Ledger  # noqa: E402


def test_resume_refuses_predictions_made_under_a_different_configuration(tmp_path):
    run_predictions([EchoSystem("sys_a")], ITEMS, tmp_path, fingerprints={"sys_a": "adapter=v1"})
    with pytest.raises(ValueError, match="fingerprint"):
        run_predictions(
            [EchoSystem("sys_a")], ITEMS, tmp_path, fingerprints={"sys_a": "adapter=v2"}
        )
    # same configuration resumes without re-running anything
    again = EchoSystem("sys_a")
    run_predictions([again], ITEMS, tmp_path, fingerprints={"sys_a": "adapter=v1"})
    assert again.calls == 0


def test_predictions_without_a_fingerprint_are_refused_unless_explicitly_adopted(tmp_path):
    run_predictions([EchoSystem("sys_a")], ITEMS, tmp_path)  # legacy: no fingerprints given
    with pytest.raises(ValueError, match="fingerprint"):
        run_predictions([EchoSystem("sys_a")], ITEMS, tmp_path, fingerprints={"sys_a": "x"})
    run_predictions([EchoSystem("sys_a")], ITEMS, tmp_path, fingerprints={"sys_a": "x"}, adopt=True)


def test_a_verdict_is_bound_to_the_exact_answer_it_judged(tmp_path):
    preds = run_predictions([EchoSystem("sys_a")], ITEMS[:2], tmp_path)
    judge_all(preds, ITEMS[:2], PromptRecorder(), tmp_path, workers=1)

    changed = {
        "sys_a": {
            k: {**v, "answer": v["answer"] + " (regenerated)"} for k, v in preds["sys_a"].items()
        }
    }
    rejudge = PromptRecorder()
    judge_all(changed, ITEMS[:2], rejudge, tmp_path, workers=1)
    assert len(rejudge.prompts) == 2, "stale verdicts for a different answer must not be reused"


def test_rag_citations_and_context_boilerplate_never_reach_the_judge(tmp_path):
    class Answer(EchoSystem):
        def answer(self, item):
            from memo.eval.systems import Prediction

            return Prediction(
                "Based on the provided context, Harvey C. Jones [nvidia-08-ceo-resignation]."
            )

    preds = run_predictions([Answer("sys_a")], ITEMS[:1], tmp_path)
    judge = PromptRecorder()
    judge_all(preds, ITEMS[:1], judge, tmp_path, workers=1)
    prompt = judge.prompts[0]
    assert "Harvey C. Jones" in prompt
    assert (
        "nvidia-08" not in prompt
        and "provided context" not in prompt.split("CANDIDATE ANSWER:")[1].split("\n")[0]
    )


def test_audit_sample_is_fixed_by_the_prediction_grid_not_by_which_verdicts_exist(tmp_path):
    preds = run_predictions([EchoSystem("sys_a"), EchoSystem("sys_b")], ITEMS, tmp_path)
    full = judge_all(preds, ITEMS, PromptRecorder(), tmp_path, workers=1)
    degraded = {
        **full,
        ("sys_a", "t:ans:0"): "judge_error",
    }  # one error must not reshuffle the sample

    class Any:
        def complete(self, messages, temperature, max_tokens=300):
            return _verdict_for(messages[-1]["content"])

    a = audit_judgements(preds, ITEMS, full, Any(), tmp_path / "a", n=5, seed=11)
    audit_judgements(preds, ITEMS, degraded, Any(), tmp_path / "b", n=5, seed=11)

    def keys(d):
        lines = (tmp_path / d / "audit.jsonl").read_text().splitlines()
        return sorted((r["system"], r["id"]) for r in map(json.loads, lines))

    assert keys("a") == keys("b")
    assert "kappa_answerable" in a and "kappa_unanswerable" in a


def test_audit_reports_exact_agreement_for_a_known_disagreement(tmp_path):
    preds = run_predictions([EchoSystem("sys_a")], ITEMS[:6], tmp_path)  # 6 answerable
    primary = {("sys_a", i.id): "correct" for i in ITEMS[:6]}

    class HalfWrong:
        def __init__(self):
            self.n = 0

        def complete(self, messages, temperature, max_tokens=300):
            self.n += 1
            return '{"verdict": "correct"}' if self.n % 2 else '{"verdict": "incorrect"}'

    rep = audit_judgements(preds, ITEMS[:6], primary, HalfWrong(), tmp_path, n=6, seed=0)
    assert rep["n"] == 6 and rep["agreement"] == pytest.approx(0.5)
    assert len(rep["disagreements"]) == 3


def test_judge_error_retry_really_calls_the_model_again_through_the_real_cache(
    tmp_path, monkeypatch
):
    """The retry is only real if the cached bad reply is dropped; uses the real caching client."""
    ledger = Ledger(tmp_path / "ledger.jsonl")
    client = OpenAICompatClient(
        RoleConfig("http://x", "k", "claude-sonnet-5-5"), ledger, tmp_path / "cache.sqlite", "judge"
    )
    replies = iter(["garbage", "still garbage", '{"verdict": "correct"}'])
    calls = []
    monkeypatch.setattr(
        client, "_api_call", lambda m, t, mt: (calls.append(1), next(replies), 5, 5)[1:]
    )
    preds = run_predictions([EchoSystem("sys_a")], ITEMS[:1], tmp_path)

    first = judge_all(preds, ITEMS[:1], client, tmp_path, workers=1)
    assert list(first.values()) == ["judge_error"] and len(calls) == 2
    second = judge_all(preds, ITEMS[:1], client, tmp_path, workers=1)
    assert list(second.values()) == ["correct"] and len(calls) == 3, (
        "re-judging must reach the model, not replay the cached garbage"
    )
