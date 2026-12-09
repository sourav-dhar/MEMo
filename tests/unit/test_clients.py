import pytest

from memo.clients import FakeClient, OpenAICompatClient
from memo.config import RoleConfig
from memo.ledger import Ledger

MSGS = [{"role": "user", "content": "What is the capital of France?"}]


def make_client(tmp_path, monkeypatch, responses):
    """An OpenAICompatClient whose API method is replaced by a counting stub."""
    cfg = RoleConfig(base_url="http://x", api_key="k", model="gemini-2.5-flash")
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
    client.cfg.model = "gemini-2.5-flash-lite"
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

    seen = []

    class FakeCompletions:
        def create(self, **kwargs):
            seen.append(dict(kwargs))
            if "temperature" in kwargs:
                raise _bad_request("`temperature` is deprecated for this model.")
            msg = types.SimpleNamespace(content="ok")
            usage = types.SimpleNamespace(prompt_tokens=3, completion_tokens=1)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)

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
        cfg,
        Ledger(tmp_path / "l.jsonl"),
        tmp_path / "c.sqlite",
        "corpus",
        extra_body={"thinking": {"type": "between_tools"}},
    )
    client._sdk = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))
    client.complete(MSGS, temperature=0.2)
    assert seen["extra_body"] == {"thinking": {"type": "between_tools"}}


# ---- fail-closed pricing (review finding: unknown model was priced at $0) ----

from memo.config import UnknownModelPrice, estimate_usd, price  # noqa: E402


def test_unknown_model_price_raises_instead_of_zero():
    with pytest.raises(UnknownModelPrice):
        price("some-typo-model", 100, 100)


def test_estimate_uses_max_tokens_as_worst_case_output():
    # claude-haiku-5-5 is (1.0, 5.0) per 1M tokens: 10k output tokens = $0.05 at minimum
    est = estimate_usd(
        "claude-haiku-5-5", [{"role": "user", "content": "x" * 300}], max_tokens=10_000
    )
    assert est >= 0.05
    assert estimate_usd("gemini-2.5-flash", MSGS, 10_000) == 0.0  # explicitly free


def test_missing_usage_is_charged_the_estimate_not_zero(tmp_path):
    import types

    class Completions:
        def create(self, **kw):
            msg = types.SimpleNamespace(content="ok")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=None)

    cfg = RoleConfig("http://x", "k", "claude-haiku-5-5")
    ledger = Ledger(tmp_path / "l.jsonl")
    client = OpenAICompatClient(cfg, ledger, tmp_path / "c.sqlite", "synth")
    client._sdk = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()))
    client.complete(MSGS, 0.1, max_tokens=10_000)
    assert ledger.spent("synth") >= 0.05


def test_client_refuses_call_that_would_cross_the_cap(tmp_path, monkeypatch):
    cfg = RoleConfig("http://x", "k", "claude-haiku-5-5")
    ledger = Ledger(tmp_path / "l.jsonl")
    ledger.record("synth", "claude-haiku-5-5", 0.99, {})
    client = OpenAICompatClient(cfg, ledger, tmp_path / "c.sqlite", "synth", cap=1.0)
    called = []
    monkeypatch.setattr(client, "_api_call", lambda *a: called.append(1) or ("x", 1, 1))
    from memo.ledger import BudgetExceeded

    with pytest.raises(BudgetExceeded):
        client.complete(MSGS, 0.1, max_tokens=10_000)  # est ~$0.05 > the remaining $0.01
    assert not called, "the paid call must not happen"


# ---- reviewers: GPT-5 models reject max_tokens and want max_completion_tokens ----


def test_client_retries_with_max_completion_tokens_when_the_model_demands_it(tmp_path):
    import types

    seen = []

    class FakeCompletions:
        def create(self, **kwargs):
            seen.append(dict(kwargs))
            if "max_tokens" in kwargs:
                raise _bad_request(
                    "Unsupported parameter: 'max_tokens' is not supported with this model. "
                    "Use 'max_completion_tokens' instead."
                )
            msg = types.SimpleNamespace(content="ok")
            usage = types.SimpleNamespace(prompt_tokens=3, completion_tokens=1)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)

    cfg = RoleConfig(base_url="http://x", api_key="k", model="gpt-5.2")
    client = OpenAICompatClient(cfg, Ledger(tmp_path / "l.jsonl"), tmp_path / "c.sqlite", "review")
    client._sdk = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))

    assert client.complete(MSGS, temperature=0.0, max_tokens=500) == "ok"
    assert "max_tokens" in seen[0] and seen[0]["max_tokens"] == 500
    assert "max_tokens" not in seen[-1] and seen[-1]["max_completion_tokens"] == 500


def test_reviewer_models_have_prices_so_the_ledger_can_cap_them():
    from memo.config import price

    assert price("gpt-5.2", 1_000_000, 0) > 0 and price("gemini-3.1-pro-preview", 1_000_000, 0) > 0
