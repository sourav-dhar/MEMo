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
    r"misconduct|fraud\w*|crimes?|criminal|bull(?:y|ies|ied|ying)|lawsuit|sued)\b",
    re.I,
)
# A *source* is a case-sensitive "per NPR" (so "per cent"/"per year" do not count), a
# reporting/speech verb, or a source noun (report, complaint, ministry, plaintiffs...).
# Bare hedges ("allegedly") name no source and never count. Attribution anywhere in the
# pair suffices: entity-style pairs have a bare-name answer and carry their source in the
# question ("which CEO did CNN report to have admitted...").
PER_SOURCE = re.compile(r"\b[Pp]er [A-Z]")
ATTRIBUTION = re.compile(
    r"\b(according to|reported|reports?|said|says|told|wrote|announced|confirmed|stated|noted|"
    r"described|claimed|testified|filed|argued|argues|suggest(?:s|ed)?|quoted|cited|cites?|"
    r"allege[sd]? (?:that|by))\b",
    re.I,
)
SOURCE_NOUN = re.compile(
    r"\b(report|article|piece|outlet|complaint|filing|plaintiffs?|prosecutors?|committee|"
    r"ministry|department|spokesperson|hearing|testimony|interview|statement|court|"
    r"investigators?|Semafor|Reuters|CNN|NPR|BBC|AP)\b"
)
NAMED_PERSON = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")


def _is_attributed(p: QAPair) -> bool:
    text = f"{p.question} {p.answer}"
    return bool(ATTRIBUTION.search(text) or SOURCE_NOUN.search(text) or PER_SOURCE.search(p.answer))


def find_unattributed(pairs: list[QAPair]) -> list[QAPair]:
    flagged = []
    for p in pairs:
        text = f"{p.question} {p.answer}"
        if ALLEGATION.search(text) and NAMED_PERSON.search(text) and not _is_attributed(p):
            flagged.append(p)
    return flagged
