"""Resumable pipeline runner: corpus -> reflection QA dataset on disk.

Each step writes a JSONL record per unit of work (chunk or group); a rerun
replays finished units from disk, so rate-limit interruptions cost nothing.
Final dataset follows the paper: Q_final = Q_ver ∪ Q_ent ∪ Q_cross.
"""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from memo.clients import Chat
from memo.corpus import Doc, chunk
from memo.synth.schemas import QAPair
from memo.synth.steps import (
    GEN_TEMPERATURE,
    step1_extract,
    step2_consolidate,
    step3_verify,
    step4_entities,
    step5_cross,
)


def _h(*parts: str) -> str:
    """Short content hash. Resume keys embed it so edited text never replays stale results."""
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:12]


def _pairs_blob(pairs: list[QAPair]) -> str:
    return json.dumps([p.to_dict() for p in pairs], sort_keys=True)


@dataclass
class PipelineStats:
    total: int
    by_kind: dict[str, int]


class _StepFile:
    """A JSONL file of {"key": ..., "pairs": [...]} records, replayable by key."""

    def __init__(self, path: Path):
        self.path = path
        self.done: dict[str, list[QAPair]] = {}
        self._lock = threading.Lock()
        if path.exists():
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                self.done[rec["key"]] = [QAPair(**p) for p in rec["pairs"]]

    def get(self, key: str) -> list[QAPair] | None:
        return self.done.get(key)

    def put(self, key: str, pairs: list[QAPair]) -> None:
        with self._lock:
            self.done[key] = pairs
            with self.path.open("a") as f:
                f.write(json.dumps({"key": key, "pairs": [p.to_dict() for p in pairs]}) + "\n")


def run_pipeline(
    client: Chat,
    docs: list[Doc],
    groups: dict[str, list[str]],
    out_dir: Path,
    max_chars: int = 6000,
    workers: int = 1,
    variant: str = "",
    temperature: float = GEN_TEMPERATURE,
) -> PipelineStats:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = {
        n: _StepFile(out_dir / f"{n}.jsonl") for n in ["step1", "step2", "step3", "step4", "step5"]
    }

    def process_doc(doc: Doc) -> tuple[list[QAPair], list[QAPair]]:
        doc_verified: list[QAPair] = []
        for ci, text in enumerate(chunk(doc, max_chars=max_chars)):
            key = f"{doc.id}#{ci}@{_h(text)}"

            extracted = steps["step1"].get(key)
            if extracted is None:
                extracted = step1_extract(client, text, temperature, variant)
                steps["step1"].put(key, extracted)

            merged = steps["step2"].get(key)
            if merged is None:
                merged = step2_consolidate(client, extracted, temperature, variant)
                steps["step2"].put(key, merged)

            verified = steps["step3"].get(key)
            if verified is None:
                verified = step3_verify(client, extracted + merged, chunk=text)
                steps["step3"].put(key, verified)
            doc_verified.extend(verified)

        key4 = f"{doc.id}@{_h(_pairs_blob(doc_verified))}"
        entity_pairs = steps["step4"].get(key4)
        if entity_pairs is None:
            entity_pairs = step4_entities(client, doc_verified, temperature, variant)
            steps["step4"].put(key4, entity_pairs)
        return doc_verified, entity_pairs

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(process_doc, docs))  # map preserves document order
    verified_by_doc = {d.id: r[0] for d, r in zip(docs, results, strict=True)}
    entities_by_doc = {d.id: r[1] for d, r in zip(docs, results, strict=True)}

    def process_group(item: tuple[str, list[str]]) -> list[QAPair]:
        topic, doc_ids = item
        group_pairs = [
            p for d in doc_ids for p in verified_by_doc.get(d, []) + entities_by_doc.get(d, [])
        ]
        key5 = f"{topic}@{_h(','.join(sorted(doc_ids)), _pairs_blob(group_pairs))}"
        done = steps["step5"].get(key5)
        if done is None:
            done = (
                step5_cross(client, group_pairs, temperature, variant) if len(doc_ids) > 1 else []
            )
            steps["step5"].put(key5, done)
        return done

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cross_pairs = [p for batch in pool.map(process_group, groups.items()) for p in batch]

    final: list[QAPair] = []
    for doc in docs:
        final.extend(verified_by_doc[doc.id])
        final.extend(entities_by_doc[doc.id])
    final.extend(cross_pairs)

    with (out_dir / "pairs.jsonl").open("w") as f:
        for p in final:
            f.write(json.dumps(p.to_dict()) + "\n")

    by_kind: dict[str, int] = {}
    for p in final:
        by_kind[p.kind] = by_kind.get(p.kind, 0) + 1
    stats = PipelineStats(total=len(final), by_kind=by_kind)
    (out_dir / "stats.json").write_text(
        json.dumps({"total": stats.total, "by_kind": by_kind}, indent=2)
    )
    return stats
