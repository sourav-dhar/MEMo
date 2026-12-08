"""Minimal BM25 over whole documents (the lexical RAG baseline)."""

from __future__ import annotations

import math
from collections import Counter

from memo.eval.metrics import normalize_text


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = list(docs)
        self.tokens = {i: normalize_text(t).split() for i, t in docs.items()}
        self.tf = {i: Counter(toks) for i, toks in self.tokens.items()}
        self.avg = (sum(len(t) for t in self.tokens.values()) / len(self.ids)) if self.ids else 0.0
        df: Counter[str] = Counter()
        for toks in self.tokens.values():
            df.update(set(toks))
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: str, doc_id: str) -> float:
        tf, length = self.tf[doc_id], len(self.tokens[doc_id])
        total = 0.0
        for term in set(normalize_text(query).split()):
            f = tf.get(term, 0)
            if f:
                norm = f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1.0))
                total += self.idf.get(term, 0.0) * f * (self.k1 + 1) / norm
        return total

    def top(self, query: str, k: int = 5) -> list[str]:
        scored = [(self.score(query, i), i) for i in self.ids]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [i for s, i in scored[:k] if s > 0]
