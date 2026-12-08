"""End-to-end, fully offline: corpus -> reflections -> training file -> memory -> protocol -> transcript.

The 'memory' here is a lookup over the generated training file. It stands in for the trained
model, so this test proves the *data path*: a fact written in a corpus doc ends up as training
data that the memory interface can answer from, and the executive protocol can surface it.
"""

import json

from memo.clients import FakeClient
from memo.corpus import load_corpus, topic_groups
from memo.executive.protocol import run_protocol
from memo.executive.render import render_markdown, render_text
from memo.memory.data import build_training_file
from memo.synth.pipeline import run_pipeline

DOC_A = """---
title: Alpha launch
topics: [alpha, launches]
---
Acme Corp launched the Alpha chip on 3 March 2026.
"""
DOC_B = """---
title: Alpha review
topics: [alpha, reviews]
---
Reviewers at Gizmo Weekly praised the Alpha chip's battery life.
"""


def qa(*items):
    return json.dumps([{"question": q, "answer": a, "kind": k} for q, a, k in items])


GENERATOR = {
    "TEXT CHUNK": qa(
        ("Who launched the Alpha chip?", "Acme Corp launched the Alpha chip.", "direct")
    ),
    "common context": qa(),
    "SELF-CONTAINMENT": json.dumps([{"index": 0, "verdict": "keep"}]),
    "named entity": qa(("Which company launched the Alpha chip?", "Acme Corp", "entity")),
    "ACROSS documents": qa(
        ("Which publication praised the chip that Acme Corp launched?", "Gizmo Weekly", "cross")
    ),
}


class LookupMemory:
    """Answers a question from the training file, like a perfectly-trained memory."""

    def __init__(self, train_path):
        self.table = {}
        for line in train_path.read_text().splitlines():
            m = json.loads(line)["messages"]
            self.table[m[0]["content"].strip().lower()] = m[1]["content"]

    def complete(self, messages, temperature, max_tokens=256):
        return self.table.get(messages[-1]["content"].strip().lower(), "I don't know.")


def test_fact_travels_from_corpus_to_final_answer(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text(DOC_A)
    (corpus / "b.md").write_text(DOC_B)
    docs = load_corpus(corpus)

    stats = run_pipeline(FakeClient(GENERATOR), docs, topic_groups(docs), tmp_path / "synth")
    assert stats.by_kind.get("cross", 0) >= 1, "step 5 must fire on the shared 'alpha' topic"

    n = build_training_file(
        tmp_path / "synth" / "pairs.jsonl",
        tmp_path / "train.jsonl",
        eval_questions=["Who makes the Alpha chip?"],
    )
    assert n >= 3

    memory = LookupMemory(tmp_path / "train.jsonl")
    executive = FakeClient(
        [
            json.dumps(
                {"sub_questions": ["Which publication praised the chip that Acme Corp launched?"]}
            ),
            json.dumps(
                {"candidates": ["Gizmo Weekly"], "entity": "Gizmo Weekly", "next_question": None}
            ),
            json.dumps({"next_question": None, "entity": None, "done": True}),
            "Gizmo Weekly praised the chip Acme Corp launched.",
        ]
    )
    t = run_protocol(executive, memory, "Who praised Acme's chip?")

    assert t.entity == "Gizmo Weekly" and t.confirmed
    grounding = [x.text for x in t.turns if x.stage == 1 and x.speaker == "memory"]
    assert grounding == ["Gizmo Weekly"], "the cross-document fact must reach the executive"
    assert "Gizmo Weekly" in t.answer

    text, md = render_text(t), render_markdown(t)
    assert "Grounding" in text and t.answer in text
    assert md.startswith("# Who praised Acme's chip?")


def test_held_out_question_never_reaches_the_memory(tmp_path):
    (tmp_path / "pairs.jsonl").write_text(
        json.dumps({"question": "Who makes the Alpha chip?", "answer": "Acme", "kind": "direct"})
        + "\n"
    )
    build_training_file(
        tmp_path / "pairs.jsonl", tmp_path / "t.jsonl", ["Who makes the Alpha chip?"]
    )
    memory = LookupMemory(tmp_path / "t.jsonl")
    assert (
        memory.complete([{"role": "user", "content": "Who makes the Alpha chip?"}], 0.1)
        == "I don't know."
    )
