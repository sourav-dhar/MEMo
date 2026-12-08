"""Run systems, judge blind, audit with a second judge. Every phase is resumable from disk."""

from __future__ import annotations

import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from memo.clients import Chat
from memo.eval.items import EvalItem
from memo.eval.judge import clean_for_judge, judge_answerable, judge_unanswerable
from memo.eval.metrics import cohens_kappa
from memo.eval.systems import System

Key = tuple[str, str]  # (system name, item id)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def _nan_to_none(x: float) -> float | None:
    return None if x != x else x  # NaN is not valid JSON


def run_predictions(
    systems: list[System],
    items: list[EvalItem],
    out_dir: Path,
    fingerprints: dict[str, str] | None = None,
    adopt: bool = False,
) -> dict[str, dict[str, dict]]:
    """Answer every item with every system. Each answer is appended to disk as soon as it
    exists, so a crash (e.g. memory OOM) loses nothing and a rerun resumes at the first gap.

    `fingerprints` maps a system to a string describing everything that shaped its answers
    (adapter hash, models, decoding settings, item set). Resuming under a different fingerprint
    is refused: silently mixing old and new predictions would mislabel the run. Predictions that
    pre-date fingerprinting are refused unless `adopt=True` explicitly vouches for them."""
    pred_dir = Path(out_dir) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, dict]] = {}
    for system in systems:
        path = pred_dir / f"{system.name}.jsonl"
        fp_path = pred_dir / f"{system.name}.fingerprint"
        if fingerprints is not None:
            want = fingerprints[system.name]
            if fp_path.exists():
                if fp_path.read_text() != want:
                    raise ValueError(
                        f"{system.name}: fingerprint mismatch (stored {fp_path.read_text()!r}, "
                        f"now {want!r}); use a new --name instead of resuming"
                    )
            elif path.exists() and path.read_text().strip() and not adopt:
                raise ValueError(
                    f"{system.name}: predictions exist with no fingerprint; pass adopt=True "
                    "(--adopt-existing) only if you know how they were produced"
                )
            fp_path.write_text(want)
        done = {r["id"]: r for r in _read_jsonl(path)}
        for item in items:
            if item.id in done:
                continue
            record = {"id": item.id, **asdict(system.answer(item))}
            with path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            done[item.id] = record
        out[system.name] = done
    return out


def _verdict(judge: Chat, item: EvalItem, pred: str) -> str:
    if item.kind == "unanswerable":
        return judge_unanswerable(judge, item.question, item.note, pred)
    return judge_answerable(judge, item.question, item.gold, pred)


def judge_all(
    predictions: dict[str, dict[str, dict]],
    items: list[EvalItem],
    judge: Chat,
    out_dir: Path,
    workers: int = 8,
    seed: int = 0,
) -> dict[Key, str]:
    """Blind, shuffled judging. The judge never sees system names, and the order is shuffled so
    no run of consecutive calls belongs to one system."""
    path = Path(out_dir) / "verdicts.jsonl"
    by_id = {i.id: i for i in items}
    # A verdict is only valid for the exact answer it judged (sha), and a recorded judge_error is
    # not a result: both are dropped so those items are judged again.
    verdicts: dict[Key, str] = {}
    for row in _read_jsonl(path):
        key = (row["system"], row["id"])
        rec = predictions.get(row["system"], {}).get(row["id"])
        if rec and row["verdict"] != "judge_error" and row.get("answer_sha") == _sha(rec["answer"]):
            verdicts[key] = row["verdict"]
    todo = [
        (system, item_id)
        for system, recs in sorted(predictions.items())
        for item_id in sorted(recs)
        if (system, item_id) not in verdicts
    ]
    random.Random(seed).shuffle(todo)

    lock = threading.Lock()

    def work(key: Key) -> None:
        system, item_id = key
        answer = predictions[system][item_id]["answer"]
        verdict = _verdict(judge, by_id[item_id], clean_for_judge(answer))
        with lock:
            verdicts[key] = verdict
            with path.open("a") as f:
                row = {
                    "system": system,
                    "id": item_id,
                    "verdict": verdict,
                    "answer_sha": _sha(answer),
                }
                f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, todo))
    return verdicts


def audit_judgements(
    predictions: dict[str, dict[str, dict]],
    items: list[EvalItem],
    primary: dict[Key, str],
    audit_judge: Chat,
    out_dir: Path,
    n: int = 30,
    seed: int = 0,
) -> dict:
    """Re-judge a fixed random sample with a second, stronger judge; report agreement.

    The sample is drawn from the full (system, item) prediction grid, so it does not depend on
    which verdicts happen to exist or have errored. Agreement is computed over sampled keys whose
    primary verdict is usable; kappa is reported separately for answerable and unanswerable items
    because 'abstained' means different things in each."""
    path = Path(out_dir) / "audit.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    by_id = {i.id: i for i in items}
    grid = [(s, i) for s in sorted(predictions) for i in sorted(predictions[s])]
    sample = random.Random(seed).sample(grid, min(n, len(grid)))
    done = {(r["system"], r["id"]): r["verdict"] for r in _read_jsonl(path)}
    for key in sample:
        if key in done:
            continue
        system, item_id = key
        answer = clean_for_judge(predictions[system][item_id]["answer"])
        done[key] = _verdict(audit_judge, by_id[item_id], answer)
        with path.open("a") as f:
            f.write(json.dumps({"system": system, "id": item_id, "verdict": done[key]}) + "\n")

    usable = [k for k in sample if primary.get(k, "judge_error") != "judge_error"]
    a = [primary[k] for k in usable]
    b = [done[k] for k in usable]

    def kappa_for(kind: str) -> float | None:
        pairs = [(x, y) for k, x, y in zip(usable, a, b, strict=True) if by_id[k[1]].kind == kind]
        if not pairs:
            return None
        return _nan_to_none(cohens_kappa([p[0] for p in pairs], [p[1] for p in pairs]))

    return {
        "n": len(usable),
        "agreement": sum(x == y for x, y in zip(a, b, strict=True)) / len(usable)
        if usable
        else 1.0,
        "kappa": _nan_to_none(cohens_kappa(a, b)),
        "kappa_answerable": kappa_for("answerable"),
        "kappa_unanswerable": kappa_for("unanswerable"),
        "disagreements": [
            {"system": k[0], "id": k[1], "primary": x, "audit": y}
            for k, x, y in zip(usable, a, b, strict=True)
            if x != y
        ],
    }
