import json

import pytest

from memo.eval.recall import recall_report, token_overlap


def test_token_overlap_is_jaccard_over_normalised_tokens():
    assert token_overlap("The cat sat", "the CAT sat!") == 1.0
    assert token_overlap("p q r s", "p q x y") == pytest.approx(2 / 6)
    assert token_overlap("", "") == 0.0  # nothing to match is not a match


def write_train(path, rows):
    path.write_text(
        "".join(
            json.dumps(
                {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
            )
            + "\n"
            for q, a in rows
        )
    )


def test_recall_report_counts_near_verbatim_and_loose_matches(tmp_path):
    train = tmp_path / "t.jsonl"
    write_train(train, [(f"q{i}?", f"alpha beta gamma delta {i}") for i in range(10)])
    answers = {
        "q0?": "alpha beta gamma delta 0",  # verbatim
        "q1?": "alpha beta gamma delta 1 extra",  # 5/6 = 0.83 -> near-verbatim
        "q2?": "alpha beta gamma",  # 3/5 = 0.6 -> loose only
    }
    rep = recall_report(train, lambda q: answers.get(q, "nothing"), n=10, seed=0)
    assert rep["n"] == 10 and rep["near_verbatim"] == 2 and rep["loose"] == 3
    assert rep["near_verbatim_rate"] == pytest.approx(0.2)


def test_recall_sample_is_seeded_and_capped_at_the_file_size(tmp_path):
    train = tmp_path / "t.jsonl"
    write_train(train, [(f"q{i}?", f"a{i}") for i in range(5)])
    seen_a, seen_b = [], []
    recall_report(train, lambda q: seen_a.append(q) or "", n=3, seed=4)
    recall_report(train, lambda q: seen_b.append(q) or "", n=3, seed=4)
    assert seen_a == seen_b and len(seen_a) == 3
    assert recall_report(train, lambda q: "", n=99, seed=4)["n"] == 5
