"""Regression tier: each test pins a bug that actually happened. Name says which."""

import json
import types

import pytest

from memo.clients import FakeClient, OpenAICompatClient
from memo.config import RoleConfig
from memo.executive.protocol import run_protocol
from memo.ledger import Ledger
from memo.synth.schemas import parse_qa_json

MSGS = [{"role": "user", "content": "q"}]

HOSTILE = [
    "",
    "   ",
    "null",
    "[]",
    "{}",
    "[[[[",
    "]]]]",
    '{"question": "x"}',
    "```",
    "```json\n```",
    '[{"question": 1, "answer": 2, "kind": "direct"}]',
    '[null, 1, "a", [], {"kind": "direct"}]',
    "[{" * 50,
    '[{"question": "q", "answer": "a", "kind": "direct"}' + "," * 100,
    "\x00\x01\x02",
    "😀" * 500,
]


@pytest.mark.parametrize("text", HOSTILE)
def test_parser_never_raises_on_hostile_generator_output(text):
    """2026-12: Haiku 5.5 returned fenced/truncated JSON and the parser dropped everything."""
    result = parse_qa_json(text, allowed_kinds={"direct"})
    assert isinstance(result, list)


def test_cache_key_includes_max_tokens(tmp_path):
    """2026-12: a reply truncated at max_tokens was cached; raising the limit must miss the cache."""
    seen = []

    class Completions:
        def create(self, **kw):
            seen.append(kw["max_tokens"])
            msg = types.SimpleNamespace(content="ok")
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=msg)],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    cfg = RoleConfig("http://x", "k", "gemini-2.5-flash")
    client = OpenAICompatClient(cfg, Ledger(tmp_path / "l.jsonl"), tmp_path / "c.sqlite", "synth")
    client._sdk = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()))
    client.complete(MSGS, 0.1, max_tokens=100)
    client.complete(MSGS, 0.1, max_tokens=5000)
    assert seen == [100, 5000]


@pytest.mark.parametrize("garbage", ["", "no json here", "{broken", "[1,2,3]", '{"candidates": 7}'])
def test_protocol_survives_a_garbage_executive(garbage):
    """The executive is an LLM: whatever it emits, the protocol must still return an answer."""
    executive = FakeClient({"[[": garbage})  # every stage prompt carries a [[MARKER]]
    memory = FakeClient({"": "Some fact."})
    t = run_protocol(executive, memory, "Anything?")
    assert isinstance(t.answer, str)


def test_protocol_transcript_matches_golden():
    """Pins the exact rendered transcript for a scripted run, so prompt/format drift is visible."""
    from pathlib import Path

    from memo.executive.render import render_text

    executive = FakeClient(
        [
            json.dumps({"sub_questions": ["Who is Earl?", "Who cared for Earl?"]}),
            json.dumps(
                {
                    "candidates": ["Linda"],
                    "entity": None,
                    "next_question": "Who is Linda to Earl?",
                    "about": "Linda",
                }
            ),
            json.dumps({"candidates": ["Linda"], "entity": "Linda", "next_question": None}),
            json.dumps(
                {"next_question": "What did Linda do for Earl?", "entity": None, "done": False}
            ),
            json.dumps({"next_question": None, "entity": None, "done": True}),
            "Linda is Earl's wife and cared for him.",
        ]
    )
    memory = FakeClient(
        [
            "Earl is a retired machinist.",
            "His wife, Linda.",
            "Linda is Earl's wife.",
            "She nursed him.",
        ]
    )
    t = run_protocol(executive, memory, "Who is Linda to Earl?")
    golden = Path(__file__).parent / "golden" / "protocol_transcript.txt"
    assert render_text(t) == golden.read_text()
