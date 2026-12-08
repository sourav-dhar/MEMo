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


# ---- review findings: significance gates in both directions; per-system H5; Wilson on thresholds ----


def big(n=20):
    """n answerable items (half 1-hop, half 2-hop) + 4 unanswerable."""
    ans = [
        EvalItem(f"b:ans:{i}", "t", "answerable", f"Q{i}?", f"G{i}", 1 if i < n // 2 else 2)
        for i in range(n)
    ]
    una = [EvalItem(f"b:una:{i}", "t", "unanswerable", f"U{i}?", note="n/a") for i in range(4)]
    return ans + una


def make(items, name, n_correct_ans, hop_pattern=None, una="abstained"):
    """Build predictions+verdicts for one system: the first n_correct_ans answerables right."""
    pr, vd = {}, {}
    k = 0
    for it in items:
        pr[it.id] = {"id": it.id, "answer": "a", "exec_calls": 1, "mem_calls": 0, "seconds": 0.0}
        if it.kind == "answerable":
            ok = (it.id in hop_pattern) if hop_pattern is not None else (k < n_correct_ans)
            k += 1
            vd[(name, it.id)] = "correct" if ok else "incorrect"
        else:
            vd[(name, it.id)] = una
    return pr, vd


def results_for(items, systems):
    preds, verd = {}, {}
    for name, (n, kw) in systems.items():
        p, v = make(items, name, n, **kw)
        preds[name] = p
        verd.update(v)
    return build_results(items, preds, verd)


def hyp(r):
    return {h["id"]: h for h in r["hypotheses"]}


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
    hyp_ = {h["id"]: h for h in r["hypotheses"]}
    # 3 right vs 0 right out of 4 is a 75-point gap, but p = 0.25: four questions cannot settle it
    assert hyp_["H1"]["status"] == "unresolved"
    assert hyp_["H7"]["status"] == "unresolved"  # 0/4 has a Wilson upper bound far above 15%
    assert hyp_["H2"]["status"].startswith("n/a")  # bm25_rag was not run
    assert hyp_["H8"]["status"].startswith("n/a")  # gold_docs was not run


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
    items = big(20)
    r = results_for(items, {"full_protocol": (18, {}), "closed_book": (0, {})})
    assert hyp(r)["H1"]["status"] == "met"  # 90% vs 0% over 20 questions: p ~ 4e-6


def test_a_one_question_loss_is_unresolved_not_not_met():
    items = big(20)
    r = results_for(items, {"full_protocol": (10, {}), "single_turn": (11, {})})
    assert hyp(r)["H3"]["status"] == "unresolved", "11 vs 10 of 20 is not a significant difference"


def test_a_significant_loss_is_not_met_and_a_significant_win_is_met():
    items = big(20)
    lose = results_for(items, {"full_protocol": (12, {}), "single_turn": (20, {})})
    win = results_for(items, {"full_protocol": (20, {}), "single_turn": (12, {})})
    assert hyp(lose)["H3"]["status"] == "not met"
    assert hyp(win)["H3"]["status"] == "met"


def test_h1_needs_both_the_gap_and_significance():
    items = big(20)
    ok = results_for(items, {"full_protocol": (18, {}), "closed_book": (2, {})})
    assert hyp(ok)["H1"]["status"] == "met"
    small = results_for(items, {"full_protocol": (3, {}), "closed_book": (1, {})})
    assert hyp(small)["H1"]["status"] == "not met"  # observed gap < 15 points


def test_h6_uses_the_wilson_lower_bound_not_the_point_estimate():
    items = big(20)  # only 4 unanswerable: 4/4 answered has Wilson lower bound ~0.51 < 0.70
    r = results_for(items, {"memory_alone": (5, {"una": "answered"})})
    assert hyp(r)["H6"]["status"] == "unresolved"


def test_h7_uses_the_wilson_upper_bound():
    items = big(20)
    r = results_for(items, {"closed_book": (0, {})})  # 0/20: upper bound ~16% > 15%
    assert hyp(r)["H7"]["status"] == "unresolved"


def test_h8_ceiling_beaten_by_noise_is_unresolved_not_not_met():
    items = big(20)
    r = results_for(items, {"gold_docs": (15, {}), "bm25_rag": (16, {})})
    assert hyp(r)["H8"]["status"] == "unresolved"


def test_h5_is_judged_per_system_so_one_system_above_the_floor_cannot_make_floor_ties_count():
    items = big(20)
    ones = {i.id for i in items if i.kind == "answerable" and i.hops == 1}
    good = results_for(
        items,
        {
            "memory_alone": (0, {"hop_pattern": set()}),  # at the floor everywhere
            "full_protocol": (0, {"hop_pattern": ones}),  # perfect 1-hop, zero 2+ hop
        },
    )
    h5 = hyp(good)["H5"]
    assert h5["status"] == "met", h5  # full_protocol shows it; memory_alone is floor -> excluded
    assert "memory_alone" in h5["evidence"] and "floor" in h5["evidence"].lower()
