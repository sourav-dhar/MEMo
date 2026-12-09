import json

import pytest

from memo.ledger import BudgetExceeded, Ledger


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "ledger.jsonl")


def test_record_appends_jsonl(ledger):
    ledger.record("synth", "qwen/qwen3.8-27b", 0.0012, {"step": 1})
    ledger.record("synth", "qwen/qwen3.8-27b", 0.0034, {"step": 2})

    lines = [json.loads(line) for line in ledger.path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["kind"] == "synth"
    assert lines[0]["usd"] == 0.0012
    assert lines[1]["meta"] == {"step": 2}


def test_spent_sums_by_kind(ledger):
    ledger.record("synth", "m", 0.10, {})
    ledger.record("synth", "m", 0.25, {})
    ledger.record("train", "gpu", 1.00, {})

    assert ledger.spent("synth") == pytest.approx(0.35)
    assert ledger.spent("train") == pytest.approx(1.00)
    assert ledger.spent("eval") == 0.0


def test_check_raises_over_cap(ledger):
    ledger.record("synth", "m", 7.99, {})
    ledger.check("synth", cap=8.0)  # under cap: fine
    ledger.record("synth", "m", 0.02, {})
    with pytest.raises(BudgetExceeded):
        ledger.check("synth", cap=8.0)


def test_check_rechecked_each_call(ledger):
    """The cap must be re-evaluated on every call, not cached."""
    ledger.record("eval", "m", 3.0, {})
    ledger.check("eval", cap=5.0)
    ledger.record("eval", "m", 3.0, {})
    with pytest.raises(BudgetExceeded):
        ledger.check("eval", cap=5.0)


def test_config_reads_extra_body_from_env(monkeypatch):
    from memo.config import Config

    for k, v in {
        "GEN_BASE_URL": "http://g",
        "GEN_API_KEY": "k",
        "GEN_MODEL": "m",
        "EXEC_BASE_URL": "http://e",
        "EXEC_API_KEY": "k",
        "EXEC_MODEL": "m",
        "GEN_EXTRA_BODY": '{"thinking": {"type": "between_tools"}}',
    }.items():
        monkeypatch.setenv(k, v)
    cfg = Config.from_env(dotenv_path=None)
    assert cfg.generator.extra_body == {"thinking": {"type": "between_tools"}}
    assert cfg.executive.extra_body is None


# ---- atomic reservations (review finding: check-then-call raced under threads) ----

import threading  # noqa: E402


def test_reserve_blocks_when_spent_plus_estimate_exceeds_cap(ledger):
    ledger.record("synth", "m", 0.70, {})
    with pytest.raises(BudgetExceeded), ledger.reserve("synth", est_usd=0.40, cap=1.0):
        pass  # 0.70 + 0.40 > 1.0 even though 0.70 alone is under the cap


def test_reserve_releases_pending_on_exception(ledger):
    with pytest.raises(ValueError), ledger.reserve("synth", est_usd=0.9, cap=1.0):
        raise ValueError("api blew up")
    with ledger.reserve("synth", est_usd=0.9, cap=1.0):  # capacity is back
        pass


def test_concurrent_reservations_never_exceed_cap(ledger):
    """8 workers all ask for 0.40 against a 1.00 cap: exactly 2 may be in flight."""
    entered, rejected = [], []
    hold = threading.Event()

    def worker():
        try:
            with ledger.reserve("synth", est_usd=0.40, cap=1.0):
                entered.append(1)
                hold.wait(5)
        except BudgetExceeded:
            rejected.append(1)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for th in threads:
        th.start()
    for _ in range(100):  # wait until every worker has either entered or been rejected
        if len(entered) + len(rejected) == 8:
            break
        threading.Event().wait(0.02)
    hold.set()
    for th in threads:
        th.join()
    assert len(entered) == 2 and len(rejected) == 6


def test_two_ledger_objects_on_one_file_share_reservations(tmp_path):
    """Separate clients/scripts in one process each build a Ledger; capacity must be shared."""
    path = tmp_path / "shared.jsonl"
    a, b = Ledger(path), Ledger(path)
    with (
        a.reserve("synth", est_usd=0.7, cap=1.0),
        pytest.raises(BudgetExceeded),
        b.reserve("synth", est_usd=0.7, cap=1.0),
    ):
        pass


# ---- reproducible generator selection (was hand-exported env vars) ----


def test_generator_role_maps_claude_models_to_anthropic(monkeypatch):
    from memo.config import generator_role

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    role = generator_role("claude-haiku-5-5")
    assert role.base_url == "https://api.anthropic.com/v1"
    assert role.api_key == "sk-test" and role.model == "claude-haiku-5-5"
    assert role.extra_body is None  # Haiku 5.5 rejects the thinking switch


def test_generator_role_sonnet_disables_hidden_reasoning(monkeypatch):
    from memo.config import generator_role

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert generator_role("claude-sonnet-5-5").extra_body == {"thinking": {"type": "between_tools"}}


def test_generator_role_rejects_unknown_provider_prefix():
    import pytest

    from memo.config import generator_role

    with pytest.raises(ValueError, match="no provider"):
        generator_role("mystery-model-9")


def test_generator_role_maps_gemini_to_its_openai_compatible_endpoint(monkeypatch):
    from memo.config import generator_role

    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    role = generator_role("gemini-2.5-flash")
    assert role.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert role.api_key == "g-test" and role.model == "gemini-2.5-flash"


def test_generator_role_maps_gpt_models_to_openai(monkeypatch):
    from memo.config import generator_role

    monkeypatch.setenv("OPENAI_API_KEY", "o-test")
    role = generator_role("gpt-5.2")
    assert role.base_url == "https://api.openai.com/v1"
    assert role.api_key == "o-test" and role.model == "gpt-5.2"
