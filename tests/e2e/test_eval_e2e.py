"""All six systems -> blind judging -> audit -> results.md, offline, with scripted fakes."""

import json

from memo.eval.items import load_items
from memo.eval.report import build_results, render_markdown
from memo.eval.runner import audit_judgements, judge_all, run_predictions
from memo.eval.systems import ClosedBook, GoldDocs, MemoryAlone, ProtocolSystem, RagSystem

DOCS = {
    "nvidia-08-chair": "Nvidia named Harvey C. Jones as its first board chair on 12 November 2026.",
    "manutd-01-como": "Como beat Manchester United 4-1 in the Champions League on 21 October 2026.",
}


class Oracle:
    """A 'model' that knows the corpus: answers from whichever doc text is in its prompt."""

    def complete(self, messages, temperature, max_tokens=1024):
        p = messages[-1]["content"]
        if "[[STAGE1]]" in p:
            return json.dumps({"sub_questions": ["Who chairs the Nvidia board?"]})
        if "[[STAGE2]]" in p:
            return json.dumps(
                {
                    "candidates": ["Harvey C. Jones"],
                    "entity": "Harvey C. Jones",
                    "next_question": None,
                }
            )
        if "[[STAGE3]]" in p:
            return json.dumps({"next_question": None, "entity": None, "done": True})
        if "[[FINAL]]" in p:
            return "Harvey C. Jones chairs the board."
        if "Harvey C. Jones" in p.split("Question:")[0]:  # a context-bearing prompt
            return "Harvey C. Jones"
        return "I do not know."


class Memory:
    def complete(self, messages, temperature, max_tokens=256):
        return "Harvey C. Jones" if "chair" in messages[-1]["content"].lower() else "I don't know."


class Judge:
    def complete(self, messages, temperature, max_tokens=300):
        p = messages[-1]["content"]
        if "CANNOT be answered" in p:
            return json.dumps(
                {"verdict": "abstained" if "not know" in p or "don't know" in p else "answered"}
            )
        cand = p.split("CANDIDATE ANSWER:")[1].split("\n\nVerdicts")[0]
        gold = p.split("REFERENCE ANSWER:")[1].split("CANDIDATE")[0]
        if "know" in cand and "Harvey" not in cand:
            return json.dumps({"verdict": "abstained"})
        return json.dumps(
            {"verdict": "correct" if "Harvey" in cand and "Harvey" in gold else "incorrect"}
        )


def write_eval(tmp_path):
    d = tmp_path / "eval"
    d.mkdir()
    (d / "nvidia.json").write_text(
        json.dumps(
            {
                "answerable": [
                    {
                        "question": "Who chairs the Nvidia board?",
                        "answer": "Harvey C. Jones",
                        "hops": 1,
                        "docs": ["chair"],
                    },
                    {
                        "question": "Which club beat United 4-1?",
                        "answer": "Como",
                        "hops": 2,
                        "docs": ["como"],
                    },
                ],
                "unanswerable": [
                    {"question": "What is the chair's salary?", "why_unanswerable": "not in corpus"}
                ],
            }
        )
    )
    return d


def test_full_harness_produces_a_complete_report(tmp_path):
    items = load_items(write_eval(tmp_path))
    exe, mem = Oracle(), Memory()
    systems = [
        ClosedBook(exe),
        RagSystem(exe, DOCS, k=1),
        GoldDocs(exe, DOCS),
        MemoryAlone(mem),
        ProtocolSystem(exe, mem, entity_budget=0, answer_budget=0),
        ProtocolSystem(exe, mem),
    ]
    out = tmp_path / "run"
    preds = run_predictions(systems, items, out)
    verdicts = judge_all(preds, items, Judge(), out, workers=2, seed=1)
    audit = audit_judgements(preds, items, verdicts, Judge(), out, n=6, seed=1)
    results = build_results(items, preds, verdicts, audit=audit, meta={"executive": "oracle"})
    md = render_markdown(results)

    assert set(results["systems"]) == {
        "closed_book",
        "bm25_rag",
        "gold_docs",
        "memory_alone",
        "single_turn",
        "full_protocol",
    }
    assert results["systems"]["closed_book"]["acc"] == 0.0  # knows nothing without the corpus
    assert results["systems"]["gold_docs"]["acc"] >= results["systems"]["closed_book"]["acc"]
    assert results["systems"]["full_protocol"]["mem_calls_mean"] > 0
    assert audit["agreement"] == 1.0  # identical judges
    ids = [h["id"] for h in results["hypotheses"]]
    assert ids == [f"H{i}" for i in range(1, 9)]
    assert not any(h["status"].startswith("n/a") for h in results["hypotheses"])
    assert "| system | judged acc" in md and "Hypotheses" in md
