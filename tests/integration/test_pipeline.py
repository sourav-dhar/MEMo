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


# ---- review finding: resume keys must follow content, not just ids ----


def test_editing_a_doc_invalidates_its_cached_steps_but_not_its_neighbours(tmp_path):
    docs = [
        Doc(id="a", title="A", text="Alpha is red.", topics=["models"]),
        Doc(id="b", title="B", text="Beta is green.", topics=["models"]),
    ]
    groups = {"models": ["a", "b"]}
    first = FakeClient(SCRIPT)
    run_pipeline(first, docs, groups, out_dir=tmp_path)

    edited = [Doc(id="a", title="A", text="Alpha is blue now.", topics=["models"]), docs[1]]
    second = FakeClient(SCRIPT)
    run_pipeline(second, edited, groups, out_dir=tmp_path)

    assert 0 < len(second.calls) < len(first.calls), (
        "the edited chunk must be regenerated (steps 1-3); the untouched doc must replay"
    )
    prompts_seen = " ".join(c["messages"][-1]["content"] for c in second.calls)
    assert "Alpha is blue now." in prompts_seen
    assert "Beta is green." not in prompts_seen


def test_adding_a_doc_to_a_group_regenerates_cross_document_pairs(tmp_path):
    a = Doc(id="a", title="A", text="Alpha.", topics=["models"])
    b = Doc(id="b", title="B", text="Beta.", topics=["models"])
    c = Doc(id="c", title="C", text="Gamma.", topics=["models"])
    run_pipeline(FakeClient(SCRIPT), [a, b], {"models": ["a", "b"]}, out_dir=tmp_path)

    second = FakeClient(SCRIPT)
    run_pipeline(second, [a, b, c], {"models": ["a", "b", "c"]}, out_dir=tmp_path)
    assert any("ACROSS documents" in x["messages"][-1]["content"] for x in second.calls), (
        "a changed group must re-run step 5, not replay the stale topic-keyed result"
    )


def test_a_variant_pass_is_not_a_replay_of_the_first_pass(tmp_path):
    docs = [Doc(id="a", title="A", text="Alpha is red.", topics=["models"])]
    first = FakeClient(SCRIPT)
    run_pipeline(first, docs, {"models": ["a"]}, out_dir=tmp_path / "p1")

    second = FakeClient(SCRIPT)
    run_pipeline(
        second,
        docs,
        {"models": ["a"]},
        out_dir=tmp_path / "p2",
        variant="Variation 2: prefer why/how questions.",
        temperature=1.0,
    )
    assert len(second.calls) == len(first.calls) > 0
    sent = " ".join(c["messages"][-1]["content"] for c in second.calls)
    assert "Variation 2" in sent
    temps = [c["temperature"] for c in second.calls]
    # generating steps use the pass temperature; the single verification call keeps its original 0.7
    assert sorted(set(temps)) == [0.7, 1.0] and temps.count(0.7) == 1
    # the first pass's prompts carry no variant, so its cache keys cannot collide with pass 2's
    assert "Variation" not in " ".join(c["messages"][-1]["content"] for c in first.calls)
