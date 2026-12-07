"""The five synthesis steps as pure functions over a Chat client."""

from __future__ import annotations

import json

from memo.clients import Chat
from memo.synth import prompts
from memo.synth.schemas import QAPair, parse_qa_json

GEN_TEMPERATURE = 0.7
MAX_TOKENS = 4096


def _ask(client: Chat, prompt: str) -> str:
    return client.complete(
        [{"role": "user", "content": prompt}],
        temperature=GEN_TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )


def _pairs_json(pairs: list[QAPair]) -> str:
    return json.dumps([p.to_dict() for p in pairs], indent=1)


def step1_extract(client: Chat, chunk: str) -> list[QAPair]:
    text = _ask(client, prompts.STEP1_EXTRACT.replace("{chunk}", chunk))
    return parse_qa_json(text, allowed_kinds={"direct", "indirect"})


def step2_consolidate(client: Chat, pairs: list[QAPair]) -> list[QAPair]:
    if not pairs:
        return []
    text = _ask(client, prompts.STEP2_CONSOLIDATE.replace("{pairs}", _pairs_json(pairs)))
    return parse_qa_json(text, allowed_kinds={"merged"})
