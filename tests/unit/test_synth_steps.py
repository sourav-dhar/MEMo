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
    fenced = "```json\n" + qa_json([{"question": "q?", "answer": "a", "kind": "direct"}]) + "\n```"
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


# ---- steps 3-4 ----

from memo.synth.steps import step3_verify, step4_entities  # noqa: E402


def test_step3_drops_and_rewrites():
    pairs = [
        QAPair(question="What did they propose?", answer="A memory model.", kind="direct"),
        QAPair(question="Who released Qwen3?", answer="Alibaba.", kind="direct"),
        QAPair(question="As noted above, why?", answer="Edge devices.", kind="indirect"),
    ]
    fake = FakeClient(
        [
            json.dumps(
                [
                    {
                        "index": 0,
                        "verdict": "rewrite",
                        "question": "What did the MeMo authors propose?",
                    },
                    {"index": 1, "verdict": "keep"},
                    {"index": 2, "verdict": "drop"},
                ]
            )
        ]
    )
    verified = step3_verify(fake, pairs, chunk=CHUNK)

    assert len(verified) == 2
    assert verified[0].question == "What did the MeMo authors propose?"
    assert verified[0].answer == "A memory model."
    assert verified[1].question == "Who released Qwen3?"


def test_step3_malformed_verdict_keeps_pair():
    pairs = [QAPair(question="q?", answer="a", kind="direct")]
    fake = FakeClient(["not json at all"])
    assert step3_verify(fake, pairs, chunk=CHUNK) == pairs


def test_step4_entity_pairs_answer_names_entity():
    pairs = [QAPair(question="Who released Qwen3?", answer="Alibaba.", kind="direct")]
    fake = FakeClient(
        [
            json.dumps(
                [
                    {
                        "question": "Which company, known for its cloud arm and the Qwen model family, released Qwen3?",
                        "answer": "Alibaba.",
                        "kind": "entity",
                    }
                ]
            )
        ]
    )
    entity_pairs = step4_entities(fake, pairs)

    assert len(entity_pairs) == 1
    assert entity_pairs[0].kind == "entity"
    assert "Alibaba" in entity_pairs[0].answer


def test_parse_salvages_complete_pairs_from_truncated_array():
    """Replies cut off at max_tokens must still yield every complete pair."""
    truncated = (
        "```json\n[\n"
        '  {"question": "q1?", "answer": "a1", "kind": "direct"},\n'
        '  {"question": "q2?", "answer": "a2", "kind": "indirect"},\n'
        '  {"question": "q3 cut off mid-sent'
    )
    pairs = parse_qa_json(truncated, allowed_kinds={"direct", "indirect"})
    assert [p.question for p in pairs] == ["q1?", "q2?"]


# ---- review finding: step 3 verdict indices are untrusted generator JSON ----


def test_step3_unhashable_or_stringy_index_does_not_crash_or_fail_open():
    pairs = [
        QAPair(question="What did they say?", answer="a", kind="direct"),
        QAPair(question="Who released Qwen3?", answer="Alibaba.", kind="direct"),
    ]
    fake = FakeClient(
        [json.dumps([{"index": [0], "verdict": "drop"}, {"index": "0", "verdict": "drop"}])]
    )
    out = step3_verify(fake, pairs, chunk=CHUNK)
    assert [p.question for p in out] == ["Who released Qwen3?"], (
        "a stringified index '0' must still apply; a list index must be ignored, not crash"
    )


# ---- experiment #20: a "pass" must differ from the first one, not replay it ----


def test_variant_text_reaches_every_generating_prompt_and_only_those():
    from memo.synth.steps import step4_entities, step5_cross

    pair = [QAPair(question="Who released Qwen3?", answer="Alibaba.", kind="direct")]
    fake = FakeClient(["[]"] * 5)
    step1_extract(fake, CHUNK, variant="VARIANT-MARK")
    step2_consolidate(fake, pair, variant="VARIANT-MARK")
    step3_verify(fake, pair, chunk=CHUNK)  # verification judges self-containment: no variant
    step4_entities(fake, pair, variant="VARIANT-MARK")
    step5_cross(fake, pair, variant="VARIANT-MARK")
    sent = [c["messages"][-1]["content"] for c in fake.calls]
    assert [("VARIANT-MARK" in s) for s in sent] == [True, True, False, True, True]


def test_temperature_is_passed_through_to_the_client():
    fake = FakeClient(["[]"])
    step1_extract(fake, CHUNK, temperature=1.0)
    assert fake.calls[0]["temperature"] == 1.0


def test_default_call_is_unchanged_by_the_new_options():
    fake = FakeClient(["[]"])
    step1_extract(fake, CHUNK)
    assert fake.calls[0]["temperature"] == 0.7
    assert "Variation" not in fake.calls[0]["messages"][-1]["content"]
