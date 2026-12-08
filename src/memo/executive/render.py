"""Render a protocol Transcript as terminal text or a shareable markdown file."""

from __future__ import annotations

from memo.executive.protocol import Transcript

STAGES = {1: "Grounding", 2: "Entity identification", 3: "Answer seeking"}


def _shown(text: str) -> str:
    return text.strip() or "(no answer)"


def render_text(t: Transcript, width: int = 88) -> str:
    rule = "-" * width
    lines = [rule, f"QUESTION  {t.question}", rule]
    for stage, name in STAGES.items():
        turns = [x for x in t.turns if x.stage == stage]
        if not turns:
            continue
        lines += ["", f"{['I', 'II', 'III'][stage - 1]}. {name}"]
        for turn in turns:
            tag = "executive" if turn.speaker == "executive" else "memory   "
            lines.append(
                f"  {tag} > {_shown(turn.text) if turn.speaker == 'memory' else turn.text}"
            )
        if stage == 2 and t.entity:
            lines.append(
                f"  entity pinned: {t.entity} ({'confirmed' if t.confirmed else 'best guess'})"
            )
    if t.entity and not any(x.stage == 2 for x in t.turns):
        lines += ["", f"entity: {t.entity} ({'confirmed' if t.confirmed else 'best guess'})"]
    lines += ["", rule, t.answer]
    return "\n".join(lines) + "\n"


def render_markdown(t: Transcript) -> str:
    out = [f"# {t.question}", ""]
    for stage, name in STAGES.items():
        turns = [x for x in t.turns if x.stage == stage]
        if not turns:
            continue
        out += [f"### {name}", ""]
        for turn in turns:
            who = "Executive" if turn.speaker == "executive" else "Memory"
            body = turn.text if turn.speaker == "executive" else _shown(turn.text)
            out += [f"> **{who}.** {body}", ">"]
        out.pop()  # trailing quote spacer
        out.append("")
    if t.entity:
        out += [f"*Entity: {t.entity} ({'confirmed' if t.confirmed else 'best guess'})*", ""]
    out += [f"**Answer.** {t.answer}", ""]
    return "\n".join(out)
