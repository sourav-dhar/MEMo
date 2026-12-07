import json

import pytest

from memo.ledger import BudgetExceeded, Ledger


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "ledger.jsonl")


def test_record_appends_jsonl(ledger):
    ledger.record("synth", "qwen/qwen3.8-27b", 0.0012, {"step": 1})
    ledger.record("synth", "qwen/qwen3.8-27b", 0.0034, {"step": 2})

    lines = [json.loads(l) for l in ledger.path.read_text().splitlines()]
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
