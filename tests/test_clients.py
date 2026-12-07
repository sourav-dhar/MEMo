import pytest

from memo.clients import FakeClient, OpenAICompatClient
from memo.config import RoleConfig
from memo.ledger import Ledger

MSGS = [{"role": "user", "content": "What is the capital of France?"}]


def make_client(tmp_path, monkeypatch, responses):
    """An OpenAICompatClient whose API method is replaced by a counting stub."""
    cfg = RoleConfig(base_url="http://x", api_key="k", model="test-model")
    ledger = Ledger(tmp_path / "ledger.jsonl")
    client = OpenAICompatClient(cfg, ledger, cache_path=tmp_path / "cache.sqlite", kind="synth")
    calls = {"n": 0}

    def fake_api(messages, temperature, max_tokens):
        calls["n"] += 1
        return responses[calls["n"] - 1], 10, 5  # text, prompt_tokens, completion_tokens

    monkeypatch.setattr(client, "_api_call", fake_api)
    return client, ledger, calls


def test_fake_client_returns_scripted():
    fake = FakeClient(["Paris", "Lyon"])
    assert fake.complete(MSGS, temperature=0.1) == "Paris"
    assert fake.complete(MSGS, temperature=0.1) == "Lyon"


def test_cache_hit_skips_api_and_ledger(tmp_path, monkeypatch):
    client, ledger, calls = make_client(tmp_path, monkeypatch, ["Paris"])
    first = client.complete(MSGS, temperature=0.1)
    second = client.complete(MSGS, temperature=0.1)

    assert first == second == "Paris"
    assert calls["n"] == 1
    assert len(ledger.path.read_text().splitlines()) == 1


def test_cache_key_varies_with_temperature_and_model(tmp_path, monkeypatch):
    client, _, calls = make_client(tmp_path, monkeypatch, ["a", "b", "c"])
    client.complete(MSGS, temperature=0.1)
    client.complete(MSGS, temperature=0.4)  # different temperature: miss
    client.cfg.model = "other-model"
    client.complete(MSGS, temperature=0.1)  # different model: miss

    assert calls["n"] == 3


def test_call_appends_ledger_before_return(tmp_path, monkeypatch):
    client, ledger, _ = make_client(tmp_path, monkeypatch, ["Paris"])
    client.complete(MSGS, temperature=0.1)

    assert ledger.spent("synth") >= 0.0
    assert len(ledger.path.read_text().splitlines()) == 1
