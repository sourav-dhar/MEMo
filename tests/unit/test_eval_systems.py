import json

from memo.clients import FakeClient
from memo.eval.items import EvalItem
from memo.eval.systems import (
    ClosedBook,
    GoldDocs,
    MemoryAlone,
    ProtocolSystem,
    RagSystem,
    resolve_docs,
)

DOCS = {
    "nvidia-08-ceo-resignation": "Nvidia named Harvey C. Jones as its first board chair on 12 November.",
    "manutd-01-como": "Como beat Manchester United 4-1 in the Champions League.",
    "ai-03-qwen": "Alibaba released Qwen 4 in April.",
}
ITEM = EvalItem(
    id="t:ans:1",
    topic="nvidia",
    kind="answerable",
    question="Who chairs the Nvidia board?",
    gold="Harvey C. Jones",
    hops=1,
    docs=("ceo-resignation",),
)
UNANS = EvalItem(id="t:una:1", topic="nvidia", kind="unanswerable", question="Salary?", note="n/a")


def test_closed_book_makes_one_executive_call_and_no_memory_call():
    exe = FakeClient(["I don't know."])
    p = ClosedBook(exe).answer(ITEM)
    assert p.answer == "I don't know." and p.exec_calls == 1 and p.mem_calls == 0
    assert "Harvey" not in exe.calls[0]["messages"][-1]["content"]


def test_rag_puts_the_retrieved_doc_in_context_and_not_the_irrelevant_ones():
    exe = FakeClient(["Harvey C. Jones"])
    p = RagSystem(exe, DOCS, k=1).answer(ITEM)
    prompt = exe.calls[0]["messages"][-1]["content"]
    assert "Harvey C. Jones as its first board chair" in prompt
    assert "Como beat" not in prompt and "Qwen 4" not in prompt
    assert p.exec_calls == 1 and p.mem_calls == 0


def test_gold_docs_uses_exactly_the_items_source_documents():
    exe = FakeClient(["ok"])
    GoldDocs(exe, DOCS).answer(ITEM)
    prompt = exe.calls[0]["messages"][-1]["content"]
    assert "Harvey C. Jones as its first board chair" in prompt and "Como beat" not in prompt


def test_gold_docs_falls_back_to_retrieval_for_unanswerable_items():
    exe = FakeClient(["cannot tell"])
    GoldDocs(exe, DOCS).answer(UNANS)  # no source docs exist: must not crash
    assert len(exe.calls) == 1


def test_resolve_docs_matches_slugs_to_prefixed_ids():
    assert resolve_docs(("ceo-resignation", "como"), DOCS) == [
        "nvidia-08-ceo-resignation",
        "manutd-01-como",
    ]
    assert resolve_docs(("nonexistent",), DOCS) == []


def test_memory_alone_asks_the_raw_question_once():
    mem = FakeClient(["Jensen Huang"])
    p = MemoryAlone(mem).answer(ITEM)
    assert mem.calls[0]["messages"][-1]["content"] == ITEM.question
    assert mem.calls[0]["temperature"] == 0.1
    assert p.answer == "Jensen Huang" and p.mem_calls == 1 and p.exec_calls == 0


def _scripted_exec():
    return FakeClient(
        {
            "[[STAGE1]]": json.dumps({"sub_questions": ["Who chairs Nvidia?", "Since when?"]}),
            "[[STAGE2]]": json.dumps(
                {"candidates": ["Harvey"], "entity": "Harvey", "next_question": None}
            ),
            "[[STAGE3]]": json.dumps(
                {"next_question": "Harvey's background?", "entity": None, "done": False}
            ),
            "[[FINAL]]": "Harvey C. Jones.",
        }
    )


def test_single_turn_is_decompose_ground_synthesise_only():
    exe, mem = _scripted_exec(), FakeClient({"?": "a fact"})
    p = ProtocolSystem(exe, mem, entity_budget=0, answer_budget=0).answer(ITEM)
    assert p.exec_calls == 2 and p.mem_calls == 2  # 1 decompose + 1 final; 2 sub-questions grounded
    assert p.answer == "Harvey C. Jones."


def test_full_protocol_uses_all_three_stages_and_reports_call_counts():
    exe, mem = _scripted_exec(), FakeClient({"?": "a fact"})
    p = ProtocolSystem(exe, mem).answer(ITEM)
    assert p.exec_calls > 2 and p.mem_calls > 2
    assert "Grounding" in p.transcript and "Answer seeking" in p.transcript
    assert p.seconds >= 0


def test_counters_are_per_item_not_cumulative():
    sys_ = ProtocolSystem(
        _scripted_exec(), FakeClient({"?": "x"}), entity_budget=0, answer_budget=0
    )
    first, second = sys_.answer(ITEM), sys_.answer(ITEM)
    assert (first.exec_calls, first.mem_calls) == (second.exec_calls, second.mem_calls)
