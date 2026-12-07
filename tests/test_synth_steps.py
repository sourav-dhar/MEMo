import json

from memo.clients import FakeClient
from memo.synth.schemas import QAPair, parse_qa_json
from memo.synth.steps import step1_extract, step2_consolidate

CHUNK = "Alibaba released Qwen3 in April. The 0.6B variant targets edge devices."


def qa_json(items: list[dict]) -> str:
    return json.dumps(items)


def test_step1_parses_direct_and_indirect():
    fake = FakeClient(
        [
            qa_json(
                [
                    {"question": "Who released Qwen3?", "answer": "Alibaba.", "kind": "direct"},
                    {
                        "question": "Why would the 0.6B variant exist?",
                        "answer": "To run on edge devices.",
                        "kind": "indirect",
                    },
                ]
            )
        ]
    )
    pairs = step1_extract(fake, CHUNK)

    assert {p.kind for p in pairs} == {"direct", "indirect"}
    assert pairs[0].question == "Who released Qwen3?"


def test_parse_skips_malformed_items():
    text = qa_json(
        [
            {"question": "ok?", "answer": "yes", "kind": "direct"},
            {"question": "missing answer", "kind": "direct"},
            {"answer": "missing question", "kind": "direct"},
            {"question": "bad kind", "answer": "x", "kind": "banana"},
        ]
    )
    pairs = parse_qa_json(text, allowed_kinds={"direct", "indirect"})

    assert len(pairs) == 1
    assert pairs[0].question == "ok?"


def test_parse_unparseable_returns_empty():
    assert parse_qa_json("I cannot help with that.", allowed_kinds={"direct"}) == []


def test_parse_tolerates_code_fences():
    fenced = "```json\n" + qa_json(
        [{"question": "q?", "answer": "a", "kind": "direct"}]
    ) + "\n```"
    pairs = parse_qa_json(fenced, allowed_kinds={"direct"})
    assert len(pairs) == 1


def test_step2_returns_merged_kind():
    existing = [
        QAPair(question="When was Qwen3 released?", answer="April.", kind="direct"),
        QAPair(question="Who released Qwen3?", answer="Alibaba.", kind="direct"),
    ]
    fake = FakeClient(
        [
            qa_json(
                [
                    {
                        "question": "Who released Qwen3, and when?",
                        "answer": "Alibaba released Qwen3 in April.",
                        "kind": "merged",
                    }
                ]
            )
        ]
    )
    merged = step2_consolidate(fake, existing)

    assert len(merged) == 1
    assert merged[0].kind == "merged"
