"""Run systems, judge blind, audit with a second judge. Every phase is resumable from disk."""

from __future__ import annotations

import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from memo.clients import Chat
from memo.eval.items import EvalItem
from memo.eval.judge import judge_answerable, judge_unanswerable
from memo.eval.metrics import cohens_kappa
from memo.eval.systems import System

Key = tuple[str, str]  # (system name, item id)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run_predictions(
    systems: list[System], items: list[EvalItem], out_dir: Path
) -> dict[str, dict[str, dict]]:
    """Answer every item with every system. Each answer is appended to disk as soon as it
    exists, so a crash (e.g. memory OOM) loses nothing and a rerun resumes at the first gap."""
    pred_dir = Path(out_dir) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, dict]] = {}
    for system in systems:
        path = pred_dir / f"{system.name}.jsonl"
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
    # a recorded judge_error is not a result: drop it so the item is judged again
    verdicts: dict[Key, str] = {
        (r["system"], r["id"]): r["verdict"]
        for r in _read_jsonl(path)
        if r["verdict"] != "judge_error"
    }
    by_id = {i.id: i for i in items}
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
        verdict = _verdict(judge, by_id[item_id], predictions[system][item_id]["answer"])
        with lock:
            verdicts[key] = verdict
            with path.open("a") as f:
                f.write(json.dumps({"system": system, "id": item_id, "verdict": verdict}) + "\n")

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
    """Re-judge a fixed random sample with a second, stronger judge; report agreement."""
    path = Path(out_dir) / "audit.jsonl"
    by_id = {i.id: i for i in items}
    keys = sorted(primary)
    sample = random.Random(seed).sample(keys, min(n, len(keys)))
    done = {(r["system"], r["id"]): r["verdict"] for r in _read_jsonl(path)}
    for key in sample:
        if key in done:
            continue
        system, item_id = key
        done[key] = _verdict(audit_judge, by_id[item_id], predictions[system][item_id]["answer"])
        with path.open("a") as f:
            f.write(json.dumps({"system": system, "id": item_id, "verdict": done[key]}) + "\n")
    a = [primary[k] for k in sample]
    b = [done[k] for k in sample]
    return {
        "n": len(sample),
        "agreement": sum(x == y for x, y in zip(a, b, strict=True)) / len(sample)
        if sample
        else 1.0,
        "kappa": cohens_kappa(a, b),
        "disagreements": [
            {"system": k[0], "id": k[1], "primary": x, "audit": y}
            for k, x, y in zip(sample, a, b, strict=True)
            if x != y
        ],
    }
