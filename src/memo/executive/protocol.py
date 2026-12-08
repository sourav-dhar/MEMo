"""Structured three-stage executive<->memory protocol (paper §4.4, App. J).

Stage 1 grounding (1 executive turn) -> Stage 2 entity identification (<=7 turns,
uncertain-streak tracker, best-candidate fallback) -> Stage 3 answer seeking (<=8 turns,
entity pivot) -> final synthesis. The memory sees only bare questions, as in training.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from memo.clients import Chat
from memo.executive import prompts
from memo.ledger import BudgetExceeded

# (executive temperature, memory temperature) per stage - paper Table 14
T_STAGE1 = (0.4, 0.1)
T_STAGE2 = (0.4, 0.1)
T_STAGE3 = (1.0, 0.3)
T_FINAL = 0.3

MAX_SUBQUESTIONS = 5  # paper: a handful of atomic sub-questions per query
MAX_ANSWER_CHARS = 400  # memory answers are short facts; cap what is replayed into prompts
NO_ANSWER = "The executive model could not produce an answer."

UNCERTAIN = re.compile(
    r"\b(don'?t know|do not know|not sure|no information|no record|unknown|unable to|cannot|can'?t)\b",
    re.I,
)


@dataclass
class Turn:
    stage: int
    speaker: str  # "executive" | "memory"
    text: str


@dataclass
class Transcript:
    question: str
    answer: str = ""
    entity: str | None = None
    confirmed: bool = False
    degraded: int = 0  # executive calls that returned nothing and fell back
    turns: list[Turn] = field(default_factory=list)


class StreakTracker:
    """Counts consecutive uncertain memory answers per candidate."""

    def __init__(self) -> None:
        self._streak: dict[str, int] = {}

    def update(self, entity: str | None, answered: bool) -> None:
        if not entity:
            return
        self._streak[entity] = 0 if answered else self._streak.get(entity, 0) + 1

    def streak(self, entity: str) -> int:
        return self._streak.get(entity, 0)

    def demote(self, ranked: list[str]) -> list[str]:
        return sorted(ranked, key=self.streak)  # stable: keeps executive order on ties

    def describe(self) -> str:
        live = {k: v for k, v in self._streak.items() if v > 0}
        return json.dumps(live) if live else "none"


def best_candidate(ranked: list[str], tracker: StreakTracker | None = None) -> str | None:
    ordered = tracker.demote(ranked) if tracker else ranked
    return ordered[0] if ordered else None


def is_uncertain(answer: str) -> bool:
    return not answer.strip() or bool(UNCERTAIN.search(answer))


def _parse(raw: str) -> dict | None:
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _as_list(value) -> list:
    """LLM control JSON is untrusted: a field meant to be a list may be anything."""
    return value if isinstance(value, list) else []


def _ask_exec(executive: Chat, prompt: str, temperature: float, t: Transcript) -> str:
    """Executive call. Only an *empty completion* (RuntimeError from the client) degrades to ''
    and is counted. Budget stops, unpriced models and auth/config errors propagate: a
    misconfigured executive must crash, not quietly produce a zeroed score."""
    try:
        return executive.complete(
            [{"role": "user", "content": prompt}], temperature=temperature, max_tokens=800
        )
    except BudgetExceeded:
        raise
    except RuntimeError:
        t.degraded += 1
        return ""


def _text(value) -> str | None:
    """Untrusted scalar from control JSON: only a non-empty string is usable."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def _ask_memory(memory: Chat, question: str, temperature: float) -> str:
    return memory.complete(
        [{"role": "user", "content": question}], temperature=temperature, max_tokens=200
    )


def _fmt(pairs: list[tuple[str, str]]) -> str:
    def cap(a: str) -> str:
        return a[:MAX_ANSWER_CHARS] + ("..." if len(a) > MAX_ANSWER_CHARS else "")

    return "\n".join(f"Q: {q}\nA: {cap(a) if a else '(no answer)'}" for q, a in pairs) or "(none)"


def run_protocol(
    executive: Chat,
    memory: Chat,
    question: str,
    entity_budget: int = 7,
    answer_budget: int = 8,
) -> Transcript:
    """Stage 1 is a single executive turn (<= MAX_SUBQUESTIONS sub-questions, paper budget 1);
    entity identification gets `entity_budget` turns and answer seeking `answer_budget`."""
    t = Transcript(question=question)
    tracker = StreakTracker()

    # ---- Stage 1: grounding -------------------------------------------------
    d = _parse(_ask_exec(executive, prompts.STAGE1.format(question=question), T_STAGE1[0], t))
    subs = [x for x in map(_text, _as_list((d or {}).get("sub_questions"))) if x]
    subs = (subs or [question])[:MAX_SUBQUESTIONS]
    grounding: list[tuple[str, str]] = []
    for sq in subs:
        ans = _ask_memory(memory, sq, T_STAGE1[1])
        grounding.append((sq, ans))
        t.turns += [Turn(1, "executive", sq), Turn(1, "memory", ans)]

    # ---- Stage 2: entity identification -------------------------------------
    candidates: list[str] = []
    history: list[tuple[str, str]] = []
    for _ in range(entity_budget):
        prompt = prompts.STAGE2.format(
            question=question,
            grounding=_fmt(grounding),
            history=_fmt(history),
            streaks=tracker.describe(),
        )
        d = _parse(_ask_exec(executive, prompt, T_STAGE2[0], t))
        if d is None:
            break
        for c in map(_text, _as_list(d.get("candidates"))):
            if c and c not in candidates:
                candidates.append(c)
        if _text(d.get("entity")):
            t.entity, t.confirmed = _text(d["entity"]), True
            break
        nq = _text(d.get("next_question"))
        if not nq:
            break
        ans = _ask_memory(memory, nq, T_STAGE2[1])
        history.append((nq, ans))
        t.turns += [Turn(2, "executive", nq), Turn(2, "memory", ans)]
        about = _text(d.get("about")) or (candidates[0] if candidates else None)
        tracker.update(about, answered=not is_uncertain(ans))

    if t.entity is None and candidates:
        t.entity, t.confirmed = best_candidate(candidates, tracker), False

    # ---- Stage 3: answer seeking (skipped when no entity was found) ----------
    facts: list[tuple[str, str]] = []
    if t.entity is not None:
        for _ in range(answer_budget):
            prompt = prompts.STAGE3.format(
                question=question,
                entity=t.entity,
                confirmed="confirmed" if t.confirmed else "unconfirmed best guess",
                grounding=_fmt(grounding),
                facts=_fmt(facts),
            )
            d = _parse(_ask_exec(executive, prompt, T_STAGE3[0], t))
            if d is None:
                break
            new = _text(d.get("entity"))
            if new and new != t.entity:  # entity pivot correction
                t.entity, t.confirmed = new, False
            nq = _text(d.get("next_question"))
            if d.get("done") or not nq:
                break
            ans = _ask_memory(memory, nq, T_STAGE3[1])
            t.turns += [Turn(3, "executive", nq), Turn(3, "memory", ans)]
            if not is_uncertain(ans):
                facts.append((nq, ans))

    # ---- Final synthesis -----------------------------------------------------
    final = prompts.FINAL.format(
        question=question,
        entity=t.entity or "none identified",
        confirmed="confirmed" if t.confirmed else "unconfirmed",
        grounding=_fmt([g for g in grounding if not is_uncertain(g[1])]),
        facts=_fmt(facts),
    )
    t.answer = _ask_exec(executive, final, T_FINAL, t).strip() or NO_ANSWER
    return t
