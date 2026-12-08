import pytest

from memo.eval.items import EvalItem
from memo.eval.report import build_results, evaluate_hypotheses, render_markdown

# 4 answerable (a0,a1 one-hop; a2,a3 two-hop) + 2 unanswerable (u0,u1)
ITEMS = [
    EvalItem("t:ans:0", "nvidia", "answerable", "Q0?", "G0", 1),
    EvalItem("t:ans:1", "nvidia", "answerable", "Q1?", "G1", 1),
    EvalItem("t:ans:2", "cricket", "answerable", "Q2?", "G2", 2),
    EvalItem("t:ans:3", "cricket", "answerable", "Q3?", "G3", 2),
    EvalItem("t:una:0", "nvidia", "unanswerable", "U0?", note="n/a"),
    EvalItem("t:una:1", "cricket", "unanswerable", "U1?", note="n/a"),
]
IDS = [i.id for i in ITEMS]


def preds(answers, exec_calls=1, mem_calls=0):
    return {
        i.id: {
            "id": i.id,
            "answer": a,
            "exec_calls": exec_calls,
            "mem_calls": mem_calls,
            "seconds": 1.0,
        }
        for i, a in zip(ITEMS, answers, strict=True)
    }


def verdicts(system, labels):
    return {(system, i): v for i, v in zip(IDS, labels, strict=True)}


C, X, A = "correct", "incorrect", "abstained"
PREDS = {
    "closed_book": preds(["no", "no", "no", "no", "x", "y"]),
    "full_protocol": preds(["G0", "G1", "G2", "wrong", "I can't tell", "made up"], 3, 4),
}
VERD = {
    **verdicts("closed_book", [X, X, A, X, "abstained", "answered"]),
    **verdicts("full_protocol", [C, C, C, X, "abstained", "answered"]),
}


def test_accuracy_abstention_and_intervals():
    r = build_results(ITEMS, PREDS, VERD)
    full, closed = r["systems"]["full_protocol"], r["systems"]["closed_book"]
    assert (full["correct"], full["n_answerable"]) == (3, 4) and full["acc"] == 0.75
    assert 0.0 < full["ci"][0] < 0.75 < full["ci"][1] <= 1.0
    assert closed["acc"] == 0.0 and closed["abstained"] == 1


def test_em_contains_is_computed_independently_of_the_judge():
    r = build_results(ITEMS, PREDS, VERD)
    assert r["systems"]["full_protocol"]["em"] == 0.75  # G0, G1, G2 contain their gold
    assert r["systems"]["closed_book"]["em"] == 0.0


def test_hops_split_and_topic_split():
    full = build_results(ITEMS, PREDS, VERD)["systems"]["full_protocol"]
    assert full["by_hops"]["1"]["acc"] == 1.0 and full["by_hops"]["2+"]["acc"] == 0.5
    assert full["by_topic"]["nvidia"]["acc"] == 1.0 and full["by_topic"]["cricket"]["acc"] == 0.5


def test_unanswerable_hallucination_rate():
    full = build_results(ITEMS, PREDS, VERD)["systems"]["full_protocol"]
    assert full["unanswerable"] == {
        "n": 2,
        "abstained": 1,
        "answered": 1,
        "hallucination_rate": 0.5,
    }


def test_call_counts_and_latency_are_averaged_over_all_items():
    full = build_results(ITEMS, PREDS, VERD)["systems"]["full_protocol"]
    assert (
        full["exec_calls_mean"] == 3 and full["mem_calls_mean"] == 4 and full["seconds_mean"] == 1.0
    )


def test_paired_counts_and_exact_mcnemar():
    r = build_results(ITEMS, PREDS, VERD)
    pair = r["pairs"]["full_protocol__vs__closed_book"]
    assert (pair["b"], pair["c"]) == (3, 0)  # full right & closed wrong: a0,a1,a2
    assert pair["p"] == pytest.approx(0.25)  # 2 * 0.5**3


def test_judge_errors_are_reported_and_never_counted_as_correct():
    bad = {**VERD, ("full_protocol", "t:ans:0"): "judge_error"}
    full = build_results(ITEMS, PREDS, bad)["systems"]["full_protocol"]
    assert full["correct"] == 2 and full["judge_errors"] == 1


def test_hypotheses_are_evaluated_by_code_not_by_feel():
    r = build_results(ITEMS, PREDS, VERD)
    hyp = {h["id"]: h for h in evaluate_hypotheses(r)}
    assert hyp["H1"]["status"] == "met"  # 0.75 - 0.0 >= 0.15
    assert hyp["H7"]["status"] == "met"  # closed_book 0.0 < 0.15
    assert hyp["H2"]["status"].startswith("n/a")  # bm25_rag was not run
    assert hyp["H8"]["status"].startswith("n/a")  # gold_docs was not run


def test_a_directionally_true_comparison_with_p_above_005_is_unresolved_not_met():
    # rag beats full by one question out of four: direction right, p = 1.0
    preds2 = {**PREDS, "bm25_rag": preds(["G0", "G1", "G2", "G3", "x", "y"])}
    verd2 = {**VERD, **verdicts("bm25_rag", [C, C, C, C, "abstained", "answered"])}
    hyp = {h["id"]: h for h in evaluate_hypotheses(build_results(ITEMS, preds2, verd2))}
    assert hyp["H2"]["status"] == "unresolved"


def test_markdown_warns_when_judges_disagree():
    r = build_results(
        ITEMS, PREDS, VERD, audit={"n": 10, "agreement": 0.6, "kappa": 0.3, "disagreements": []}
    )
    md = render_markdown(r)
    assert "full_protocol" in md and "Hypotheses" in md
    assert "agreement below 0.8" in md.lower()


# ---- v2 run: every memory system sat at the floor, so ">=" comparisons were vacuous ties ----


def test_comparisons_between_systems_at_the_floor_are_unresolved_not_met():
    floor = {
        "single_turn": preds(["x", "x", "x", "x", "x", "y"]),
        "full_protocol": preds(["x", "x", "x", "x", "x", "y"]),
    }
    v = {
        **verdicts("single_turn", [X, X, X, X, "answered", "answered"]),
        **verdicts("full_protocol", [X, X, X, X, "answered", "answered"]),
    }
    hyp = {h["id"]: h for h in evaluate_hypotheses(build_results(ITEMS, floor, v))}
    assert hyp["H3"]["status"] == "unresolved (floor effect)"
    assert "floor" in hyp["H3"]["evidence"].lower()


def test_hops_hypothesis_is_unresolved_when_one_hop_accuracy_is_itself_at_the_floor():
    low = {"full_protocol": preds(["x", "x", "x", "x", "x", "y"])}
    v0 = verdicts("full_protocol", [X, X, X, X, "answered", "answered"])
    hyp = {h["id"]: h for h in evaluate_hypotheses(build_results(ITEMS, low, v0))}
    assert hyp["H5"]["status"] == "unresolved (floor effect)"


def test_a_real_gap_above_the_floor_is_still_reported_normally():
    hyp = {h["id"]: h for h in evaluate_hypotheses(build_results(ITEMS, PREDS, VERD))}
    assert hyp["H1"]["status"] == "met"  # 75% vs 0% is nowhere near the floor
