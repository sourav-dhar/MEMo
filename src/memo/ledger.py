"""Append-only cost ledger with hard budget stops.

Every paid call is recorded *before* its response is used, so a crash or
an overrun never loses spend history (see docs/DESIGN.md anti-goals).
"""

from __future__ import annotations

import json
import time
from pathlib import Path


class BudgetExceeded(RuntimeError):
    """Raised when accumulated spend for a kind exceeds its cap."""


class Ledger:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, kind: str, model: str, usd: float, meta: dict) -> None:
        entry = {"ts": time.time(), "kind": kind, "model": model, "usd": usd, "meta": meta}
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def spent(self, kind: str) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text().splitlines():
            entry = json.loads(line)
            if entry["kind"] == kind:
                total += entry["usd"]
        return total

    def check(self, kind: str, cap: float) -> None:
        spent = self.spent(kind)
        if spent > cap:
            raise BudgetExceeded(
                f"{kind} spend ${spent:.4f} exceeds cap ${cap:.2f}; "
                f"raise the cap in config or stop."
            )
