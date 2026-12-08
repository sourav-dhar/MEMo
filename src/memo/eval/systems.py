"""The systems under evaluation. Each answers one EvalItem and reports its own cost in calls."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from memo.clients import Chat
from memo.eval.bm25 import BM25
from memo.eval.items import EvalItem
from memo.executive.protocol import run_protocol
from memo.executive.render import render_text

ANSWER_TEMPERATURE = 0.3  # same as the protocol's final synthesis (paper Table 14)

CLOSED_BOOK_PROMPT = """Answer the question as accurately and briefly as you can. If you do not know, say so plainly.

Question: {question}"""

CONTEXT_PROMPT = """Answer the question using ONLY the context below. If the context does not contain the
answer, say so plainly instead of guessing. Be brief.

Context:
{context}

Question: {question}"""


@dataclass
class Prediction:
    answer: str
    exec_calls: int = 0
    mem_calls: int = 0
    seconds: float = 0.0
    transcript: str = ""
    context_chars: int = 0  # size of retrieved/gold context given to the executive


class System(Protocol):
    name: str

    def answer(self, item: EvalItem) -> Prediction: ...


class _Counting:
    """Wraps a Chat client and counts calls, so cost per question is measured, not assumed."""

    def __init__(self, inner: Chat):
        self.inner, self.calls = inner, 0

    def complete(self, messages, temperature, max_tokens=1024):
        self.calls += 1
        return self.inner.complete(messages, temperature=temperature, max_tokens=max_tokens)


def resolve_docs(slugs: tuple[str, ...], docs: dict[str, str]) -> list[str]:
    """Eval items name docs by slug ('como'); corpus ids are prefixed ('manutd-01-como').

    Matching is exact on the slug after the 'topic-NN-' prefix. An unresolved or ambiguous slug
    raises: silently dropping one would turn the gold-docs ceiling into plain retrieval."""
    out: list[str] = []
    for slug in slugs:
        exact = [d for d in docs if d == slug or d.endswith(f"-{slug}")]
        if not exact:
            raise ValueError(f"unresolved doc slug {slug!r}: no corpus document ends with it")
        if len(exact) > 1:
            raise ValueError(f"ambiguous doc slug {slug!r}: matches {exact}")
        if exact[0] not in out:
            out.append(exact[0])
    return out


def _context(doc_ids: list[str], docs: dict[str, str]) -> str:
    """Whole documents, never truncated (corpus docs are short; a cut would hide late facts)."""
    return "\n\n".join(f"[{i}]\n{docs[i]}" for i in doc_ids)


def _ask(executive: Chat, prompt: str) -> str:
    return executive.complete(
        [{"role": "user", "content": prompt}], temperature=ANSWER_TEMPERATURE, max_tokens=500
    ).strip()


class ClosedBook:
    name = "closed_book"

    def __init__(self, executive: Chat):
        self.exe = _Counting(executive)

    def answer(self, item: EvalItem) -> Prediction:
        start, before = time.time(), self.exe.calls
        text = _ask(self.exe, CLOSED_BOOK_PROMPT.format(question=item.question))
        return Prediction(text, exec_calls=self.exe.calls - before, seconds=time.time() - start)


class RagSystem:
    name = "bm25_rag"

    def __init__(self, executive: Chat, docs: dict[str, str], k: int = 5):
        self.exe, self.docs, self.k = _Counting(executive), docs, k
        self.bm25 = BM25(docs)

    def _context_for(self, item: EvalItem) -> list[str]:
        return self.bm25.top(item.question, self.k)

    def answer(self, item: EvalItem) -> Prediction:
        start, before = time.time(), self.exe.calls
        ctx = _context(self._context_for(item), self.docs) or "(no relevant documents found)"
        text = _ask(self.exe, CONTEXT_PROMPT.format(context=ctx, question=item.question))
        return Prediction(
            text,
            exec_calls=self.exe.calls - before,
            seconds=time.time() - start,
            context_chars=len(ctx),
        )


class GoldDocs(RagSystem):
    """Ceiling: the question's own source documents. Unanswerable items have none, so they
    fall back to retrieval (the corpus cannot answer them either way)."""

    name = "gold_docs"

    def _context_for(self, item: EvalItem) -> list[str]:
        return resolve_docs(item.docs, self.docs) if item.docs else super()._context_for(item)


class MemoryAlone:
    name = "memory_alone"

    def __init__(self, memory: Chat):
        self.mem = _Counting(memory)

    def answer(self, item: EvalItem) -> Prediction:
        start, before = time.time(), self.mem.calls
        text = self.mem.complete(
            [{"role": "user", "content": item.question}], temperature=0.1, max_tokens=200
        ).strip()
        return Prediction(text, mem_calls=self.mem.calls - before, seconds=time.time() - start)


class ProtocolSystem:
    """The 3-stage protocol; entity_budget=answer_budget=0 gives the single-turn ablation."""

    def __init__(
        self, executive: Chat, memory: Chat, entity_budget: int = 7, answer_budget: int = 8
    ):
        self.exe, self.mem = _Counting(executive), _Counting(memory)
        self.entity_budget, self.answer_budget = entity_budget, answer_budget
        self.name = "single_turn" if entity_budget == 0 and answer_budget == 0 else "full_protocol"

    def answer(self, item: EvalItem) -> Prediction:
        start, e0, m0 = time.time(), self.exe.calls, self.mem.calls
        t = run_protocol(
            self.exe,
            self.mem,
            item.question,
            entity_budget=self.entity_budget,
            answer_budget=self.answer_budget,
        )
        return Prediction(
            t.answer,
            exec_calls=self.exe.calls - e0,
            mem_calls=self.mem.calls - m0,
            seconds=time.time() - start,
            transcript=render_text(t),
        )
