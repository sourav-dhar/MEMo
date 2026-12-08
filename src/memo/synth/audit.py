"""Heuristic audit: allegation language about a named person with no attribution in the answer.

This is a *candidate finder* for human review, not a verdict: it errs toward flagging.
Official actions (a club sacking a manager, a company announcing a resignation) are facts
and are deliberately not treated as allegations.
"""

from __future__ import annotations

import re

from memo.synth.schemas import QAPair

ALLEGATION = re.compile(
    r"\b(accus\w*|alleg\w*|affair|spy|spies|espionage|smuggl\w*|unfaithful|scandal|"
    r"misconduct|fraud\w*|crimes?|criminal|bully\w*|lawsuit|sued)\b",
    re.I,
)
# a *source*: "per NPR" (case-sensitive source name, so "per cent"/"per year" do not count)
# or a speech/report verb. Bare hedges ("allegedly") name no source and do not count.
PER_SOURCE = re.compile(r"\b[Pp]er [A-Z]")
ATTRIBUTION = re.compile(
    r"\b(according to|reported|reports|said|told|wrote|announced|confirmed|stated|noted|"
    r"described|claimed|testified|filed)\b",
    re.I,
)
NAMED_PERSON = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")


def find_unattributed(pairs: list[QAPair]) -> list[QAPair]:
    flagged = []
    for p in pairs:
        text = f"{p.question} {p.answer}"
        if (
            ALLEGATION.search(text)
            and NAMED_PERSON.search(text)
            and not (ATTRIBUTION.search(p.answer) or PER_SOURCE.search(p.answer))
        ):
            flagged.append(p)
    return flagged
