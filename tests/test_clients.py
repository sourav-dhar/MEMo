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


def _bad_request(message: str):
    """An openai.BadRequestError without needing an HTTP response object."""
    import openai

    class _Err(openai.BadRequestError):
        def __init__(self, msg):
            Exception.__init__(self, msg)

    return _Err(message)


def test_retries_without_temperature_when_model_rejects_it(tmp_path):
    """Newer models reject `temperature`; the client must retry once without it."""
    import types

    import openai

    seen = []

    class FakeCompletions:
        def create(self, **kwargs):
            seen.append(dict(kwargs))
            if "temperature" in kwargs:
                raise _bad_request("`temperature` is deprecated for this model.")
            msg = types.SimpleNamespace(content="ok")
            usage = types.SimpleNamespace(prompt_tokens=3, completion_tokens=1)
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=msg)], usage=usage
            )

    cfg = RoleConfig(base_url="http://x", api_key="k", model="claude-sonnet-5-5")
    client = OpenAICompatClient(cfg, Ledger(tmp_path / "l.jsonl"), tmp_path / "c.sqlite", "corpus")
    client._sdk = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))

    assert client.complete(MSGS, temperature=0.2) == "ok"
    assert "temperature" in seen[0] and "temperature" not in seen[1]


def test_empty_response_is_not_cached_and_raises(tmp_path, monkeypatch):
    """A truncated/empty reply must raise and must never poison the cache."""
    client, ledger, calls = make_client(tmp_path, monkeypatch, ["", "Paris"])
    with pytest.raises(RuntimeError, match="empty"):
        client.complete(MSGS, temperature=0.1)
    # the retry must reach the API again, not replay the empty string
    assert client.complete(MSGS, temperature=0.1) == "Paris"
    assert calls["n"] == 2


def test_extra_body_is_forwarded_to_sdk(tmp_path):
    import types

    seen = {}

    class FakeCompletions:
        def create(self, **kwargs):
            seen.update(kwargs)
            msg = types.SimpleNamespace(content="ok")
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=msg)],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    cfg = RoleConfig(base_url="http://x", api_key="k", model="claude-sonnet-5-5")
    client = OpenAICompatClient(
        cfg, Ledger(tmp_path / "l.jsonl"), tmp_path / "c.sqlite", "corpus",
        extra_body={"thinking": {"type": "between_tools"}},
    )
    client._sdk = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))
    client.complete(MSGS, temperature=0.2)
    assert seen["extra_body"] == {"thinking": {"type": "between_tools"}}
