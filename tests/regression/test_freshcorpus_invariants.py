"""Regression tier: invariants of the reviewed FreshCorpus that no future edit may break."""

import json
import re
from pathlib import Path

from memo.corpus import load_corpus, topic_groups

FRESH = Path(__file__).resolve().parents[2] / "data" / "freshcorpus"


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def test_freshcorpus_loads_and_groups():
    docs = load_corpus(FRESH)
    assert len(docs) >= 50
    assert all(d.title and len(d.topics) >= 2 for d in docs)
    groups = topic_groups(docs)
    shared = [t for t, ids in groups.items() if len(ids) >= 3]
    assert len(shared) >= 8, "step 5 needs real cross-document links"


import pytest  # noqa: E402

EVAL_DIRS = [d for d in (FRESH / "eval", FRESH / "eval_v2") if d.is_dir()]


@pytest.mark.parametrize("eval_dir", EVAL_DIRS, ids=lambda p: p.name)
def test_freshcorpus_eval_sets_are_well_formed_and_do_not_leak(eval_dir):
    docs = {d.id: d.text for d in load_corpus(FRESH)}
    corpus_words = {i: " " + " ".join(_words(t)) + " " for i, t in docs.items()}
    answerable = 0
    for path in sorted(eval_dir.glob("*.json")):
        data = json.loads(path.read_text())
        assert len(data["unanswerable"]) >= 3, path.name
        for q in data["answerable"]:
            answerable += 1
            assert q["answer"] and q["docs"], q["question"]
            qw = _words(q["question"])
            for i in range(max(0, len(qw) - 5)):
                gram = " " + " ".join(qw[i : i + 6]) + " "
                assert not any(gram in t for t in corpus_words.values()), (
                    f"eval question leaks verbatim: {q['question']!r}"
                )
    assert answerable >= 30


def test_training_set_built_from_committed_pairs_contains_no_eval_question(tmp_path):
    """Builds the training set the same way the trainer's entrypoint does. It cannot pass
    vacuously: the committed synthesis output must exist, and every eval file is loaded."""
    from memo.memory.data import (
        _normalize,
        build_training_set,
        default_eval_dirs,
        load_eval_questions,
    )

    pairs = Path(__file__).resolve().parents[2] / "runs" / "synth" / "freshcorpus" / "pairs.jsonl"
    assert pairs.exists(), "runs/synth/freshcorpus/pairs.jsonl must stay committed"
    report = build_training_set(pairs, tmp_path / "train.jsonl", default_eval_dirs(FRESH))

    assert report["rows"] > 3000
    held_out = {_normalize(q) for q in load_eval_questions(default_eval_dirs(FRESH))}
    assert len(held_out) >= 56  # v1 alone has 56; v2 adds ~130 more
    for line in (tmp_path / "train.jsonl").read_text().splitlines():
        question = json.loads(line)["messages"][0]["content"]
        assert _normalize(question) not in held_out, question
    assert report["quarantined"] > 0, "the audit should be catching unattributed allegations"


def test_judge_prompt_templates_contain_no_eval_gold_answer():
    """The judge's own instructions must not prime it with a real gold answer."""
    from memo.eval.judge import ANSWERABLE_PROMPT, UNANSWERABLE_PROMPT

    template_words = " " + " ".join(_words(ANSWERABLE_PROMPT + UNANSWERABLE_PROMPT)) + " "
    for path in (FRESH / "eval").glob("*.json"):
        for q in json.loads(path.read_text())["answerable"]:
            # the leading clause is the "headline" answer, e.g. "Harvey C. Jones" from
            # "Harvey C. Jones, a former CEO of Synopsys"; match that, not the whole sentence
            gold = " ".join(_words(q["answer"].split(",")[0].split(";")[0]))
            if len(gold.split()) >= 2:  # single common words are not a leak
                assert f" {gold} " not in template_words, (
                    f"gold answer in judge prompt: {q['answer']}"
                )
