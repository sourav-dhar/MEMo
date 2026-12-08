"""Append-only cost ledger with hard budget stops.

Every paid call is recorded *before* its response is used, so a crash or
an overrun never loses spend history (see docs/DESIGN.md anti-goals).
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class BudgetExceeded(RuntimeError):
    """Raised when accumulated spend for a kind exceeds its cap."""


# One lock and one pending-reservation table per ledger FILE, shared by every Ledger object
# in this process (separate clients and scripts each build their own Ledger). Cross-process
# reservations are not visible; run one paid job per ledger at a time.
_SHARED: dict[Path, tuple[threading.Lock, dict[str, float]]] = {}
_SHARED_GUARD = threading.Lock()


class Ledger:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        key = self.path.resolve()
        with _SHARED_GUARD:
            self._lock, self._pending = _SHARED.setdefault(key, (threading.Lock(), {}))

    def record(self, kind: str, model: str, usd: float, meta: dict) -> None:
        entry = {"ts": time.time(), "kind": kind, "model": model, "usd": usd, "meta": meta}
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def spent(self, kind: str) -> float:
        with self._lock:
            return self._spent_unlocked(kind)

    def _spent_unlocked(self, kind: str) -> float:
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

    @contextmanager
    def reserve(self, kind: str, est_usd: float, cap: float | None = None):
        """Atomically claim worst-case budget for one in-flight paid call.

        The check and the claim happen under one lock, so N concurrent workers cannot all
        pass the cap check before any of them has recorded spend. The claim is released
        when the block exits (the caller records the real cost inside the block).
        """
        with self._lock:
            if cap is not None:
                committed = self._spent_unlocked(kind) + self._pending.get(kind, 0.0)
                if committed + est_usd > cap:
                    raise BudgetExceeded(
                        f"{kind}: ${committed:.4f} committed + ${est_usd:.4f} estimated "
                        f"would exceed cap ${cap:.2f}"
                    )
            self._pending[kind] = self._pending.get(kind, 0.0) + est_usd
        try:
            yield
        finally:
            with self._lock:
                self._pending[kind] -= est_usd
