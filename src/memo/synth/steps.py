"""The five synthesis steps as pure functions over a Chat client."""

from __future__ import annotations

import json

from memo.clients import Chat
from memo.synth import prompts
from memo.synth.schemas import QAPair, parse_qa_json

GEN_TEMPERATURE = 0.7
MAX_TOKENS = 12000


def _ask(client: Chat, prompt: str, temperature: float = GEN_TEMPERATURE, variant: str = "") -> str:
    """`variant` is appended to generating prompts so a later synthesis pass explores different
    angles instead of replaying the first (cache keys include the prompt, so it is a new call)."""
    if variant:
        prompt = f"{prompt}\n\n{variant}"
    return client.complete(
        [{"role": "user", "content": prompt}], temperature=temperature, max_tokens=MAX_TOKENS
    )


def _pairs_json(pairs: list[QAPair]) -> str:
    return json.dumps([p.to_dict() for p in pairs], indent=1)


def step1_extract(
    client: Chat, chunk: str, temperature: float = GEN_TEMPERATURE, variant: str = ""
) -> list[QAPair]:
    text = _ask(client, prompts.STEP1_EXTRACT.replace("{chunk}", chunk), temperature, variant)
    return parse_qa_json(text, allowed_kinds={"direct", "indirect"})


def step2_consolidate(
    client: Chat, pairs: list[QAPair], temperature: float = GEN_TEMPERATURE, variant: str = ""
) -> list[QAPair]:
    if not pairs:
        return []
    text = _ask(
        client,
        prompts.STEP2_CONSOLIDATE.replace("{pairs}", _pairs_json(pairs)),
        temperature,
        variant,
    )
    return parse_qa_json(text, allowed_kinds={"merged"})


def step3_verify(client: Chat, pairs: list[QAPair], chunk: str) -> list[QAPair]:
    """Keep / rewrite / drop each pair for self-containment.

    On an unparseable verdict response, keeps all pairs unchanged: a flaky
    generator must never destroy upstream work.
    """
    if not pairs:
        return []
    prompt = prompts.STEP3_VERIFY.replace("{chunk}", chunk).replace("{pairs}", _pairs_json(pairs))
    text = _ask(client, prompt)
    try:
        raw = text.strip()
        start, end = raw.find("["), raw.rfind("]")
        verdicts = json.loads(raw[start : end + 1]) if start != -1 and end > start else None
    except json.JSONDecodeError:
        verdicts = None
    if not isinstance(verdicts, list):
        return pairs

    by_index: dict[int, dict] = {}
    for v in verdicts:
        if not isinstance(v, dict):
            continue
        idx = v.get("index")
        if isinstance(idx, str) and idx.strip().isdigit():
            idx = int(idx)
        if isinstance(idx, int) and not isinstance(idx, bool):  # lists/dicts/bools are ignored
            by_index[idx] = v
    kept: list[QAPair] = []
    for i, pair in enumerate(pairs):
        verdict = by_index.get(i, {"verdict": "keep"})
        action = verdict.get("verdict", "keep")
        if action == "drop":
            continue
        if action == "rewrite" and verdict.get("question"):
            pair = QAPair(
                question=str(verdict["question"]).strip(), answer=pair.answer, kind=pair.kind
            )
        kept.append(pair)
    return kept


def step4_entities(
    client: Chat, pairs: list[QAPair], temperature: float = GEN_TEMPERATURE, variant: str = ""
) -> list[QAPair]:
    if not pairs:
        return []
    text = _ask(
        client, prompts.STEP4_ENTITIES.replace("{pairs}", _pairs_json(pairs)), temperature, variant
    )
    return parse_qa_json(text, allowed_kinds={"entity"})


def step5_cross(
    client: Chat, group_pairs: list[QAPair], temperature: float = GEN_TEMPERATURE, variant: str = ""
) -> list[QAPair]:
    if not group_pairs:
        return []
    text = _ask(
        client,
        prompts.STEP5_CROSS.replace("{pairs}", _pairs_json(group_pairs)),
        temperature,
        variant,
    )
    return parse_qa_json(text, allowed_kinds={"cross"})
