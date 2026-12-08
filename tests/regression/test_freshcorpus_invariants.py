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


def test_freshcorpus_eval_sets_are_well_formed_and_do_not_leak():
    docs = {d.id: d.text for d in load_corpus(FRESH)}
    corpus_words = {i: " " + " ".join(_words(t)) + " " for i, t in docs.items()}
    answerable = 0
    for path in sorted((FRESH / "eval").glob("*.json")):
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


def test_training_file_contains_no_eval_question():
    """The shipped training set must never contain a held-out eval question."""
    train = Path(__file__).resolve().parents[2] / "runs" / "train" / "freshcorpus.jsonl"
    if not train.exists():
        return  # training file is a build artifact; checked wherever it exists
    from memo.memory.data import _normalize

    held_out = set()
    for path in (FRESH / "eval").glob("*.json"):
        data = json.loads(path.read_text())
        held_out |= {_normalize(q["question"]) for q in data["answerable"] + data["unanswerable"]}
    for line in train.read_text().splitlines():
        q = json.loads(line)["messages"][0]["content"]
        assert _normalize(q) not in held_out, q
