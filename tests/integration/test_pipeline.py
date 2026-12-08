import json

from memo.clients import FakeClient
from memo.corpus import Doc
from memo.synth.pipeline import run_pipeline
from memo.synth.schemas import QAPair
from memo.synth.steps import step5_cross


def qa(items):
    return json.dumps(items)


def test_step5_cross_pairs():
    group_pairs = [
        QAPair(question="Who released Qwen3?", answer="Alibaba.", kind="direct"),
        QAPair(question="Who released Gemma-3?", answer="Google.", kind="direct"),
    ]
    fake = FakeClient(
        [
            qa(
                [
                    {
                        "question": "Which two companies each released a small open model family?",
                        "answer": "Alibaba (Qwen3) and Google (Gemma-3).",
                        "kind": "cross",
                    }
                ]
            )
        ]
    )
    pairs = step5_cross(fake, group_pairs)
    assert len(pairs) == 1
    assert pairs[0].kind == "cross"


DOCS = [
    Doc(id="a", title="A", text="Alibaba released Qwen3.", topics=["models"]),
    Doc(id="b", title="B", text="Google released Gemma-3.", topics=["models"]),
]
GROUPS = {"models": ["a", "b"]}

# every step answers with one pair of the right kind
SCRIPT = {
    "TEXT CHUNK": qa([{"question": "q?", "answer": "a", "kind": "direct"}]),
    "common context": qa([{"question": "m?", "answer": "a", "kind": "merged"}]),
    "SELF-CONTAINMENT": qa([{"index": 0, "verdict": "keep"}, {"index": 1, "verdict": "keep"}]),
    "named entity": qa([{"question": "e?", "answer": "a", "kind": "entity"}]),
    "ACROSS documents": qa([{"question": "x?", "answer": "a", "kind": "cross"}]),
}


def test_pipeline_writes_all_artifacts(tmp_path):
    fake = FakeClient(SCRIPT)
    stats = run_pipeline(fake, DOCS, GROUPS, out_dir=tmp_path)

    for name in ["step1", "step2", "step3", "step4", "step5"]:
        assert (tmp_path / f"{name}.jsonl").exists(), name
    pairs = [json.loads(line) for line in (tmp_path / "pairs.jsonl").read_text().splitlines()]
    assert stats.total == len(pairs) > 0
    kinds = {p["kind"] for p in pairs}
    assert "cross" in kinds and "entity" in kinds
    assert json.loads((tmp_path / "stats.json").read_text())["total"] == stats.total


def test_pipeline_resumes_skipping_done_chunks(tmp_path):
    fake1 = FakeClient(SCRIPT)
    run_pipeline(fake1, DOCS, GROUPS, out_dir=tmp_path)
    first_run_calls = len(fake1.calls)

    fake2 = FakeClient(SCRIPT)
    run_pipeline(fake2, DOCS, GROUPS, out_dir=tmp_path)

    assert len(fake2.calls) == 0, "second run must replay from disk, not call the generator"
    assert first_run_calls > 0


def test_parallel_workers_match_sequential_output(tmp_path):
    docs = [
        Doc(id=f"d{i}", title=str(i), text=f"Fact number {i}.", topics=["models"]) for i in range(6)
    ]
    groups = {"models": [d.id for d in docs]}

    run_pipeline(FakeClient(SCRIPT), docs, groups, out_dir=tmp_path / "seq", workers=1)
    run_pipeline(FakeClient(SCRIPT), docs, groups, out_dir=tmp_path / "par", workers=4)

    seq = (tmp_path / "seq" / "pairs.jsonl").read_text()
    par = (tmp_path / "par" / "pairs.jsonl").read_text()
    assert par == seq, "parallelism must not change the dataset or its order"
    # a parallel run is also fully resumable
    again = FakeClient(SCRIPT)
    run_pipeline(again, docs, groups, out_dir=tmp_path / "par", workers=4)
    assert len(again.calls) == 0
