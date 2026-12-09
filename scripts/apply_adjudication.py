"""Apply data/freshcorpus/eval_v2_review/adjudication.json to eval_v2 and write docs/EVAL_V2_REVIEW.md.

Idempotent: a ruling is looked up by the item's ORIGINAL question (its id is a hash of the question),
so re-running after the edits have been applied changes nothing.
"""

import json
from pathlib import Path

from memo.eval.items import load_items

EVAL = Path("data/freshcorpus/eval_v2")
REV = Path("data/freshcorpus/eval_v2_review")


def apply_rulings(entries: dict, rulings: dict, originals: dict) -> tuple[dict, list[dict]]:
    """entries: {"answerable": [...], "unanswerable": [...]} for one topic. rulings: id -> ruling.
    originals: id -> original question. Returns (new entries, change log)."""
    log: list[dict] = []
    by_q = {q: i for i, q in originals.items()}
    new = {"answerable": [], "unanswerable": []}
    for kind in ("answerable", "unanswerable"):
        for e in entries[kind]:
            rid = by_q.get(e["question"])
            r = rulings.get(rid) if rid else None
            if r is None or r["do"] == "keep":
                new[kind].append(e)
                continue
            before = {"question": e["question"], "answer": e.get("answer"), "hops": e.get("hops")}
            if r["do"] == "drop":
                log.append(
                    {"id": rid, "do": "drop", "before": before, "after": None, "why": r["why"]}
                )
                continue
            e = dict(e)
            if "q" in r:
                e["question"] = r["q"]
            if "a" in r:
                e["answer"] = r["a"]
            if r["do"] == "demote":
                e["hops"] = 1
                e["docs"] = [d for d in e["docs"] if r["keep_doc"] in d]
                assert len(e["docs"]) == 1, (
                    f"{rid}: keep_doc {r['keep_doc']!r} must match exactly one doc"
                )
            after = {"question": e["question"], "answer": e.get("answer"), "hops": e.get("hops")}
            new[kind].append(e)
            if after != before:  # re-applying an already-applied ruling is a silent no-op
                log.append(
                    {"id": rid, "do": r["do"], "before": before, "after": after, "why": r["why"]}
                )
    return new, log


def main() -> None:
    rulings = json.loads((REV / "adjudication.json").read_text())
    originals = {i.id: i.question for i in load_items(EVAL)}
    # ids of already-edited items no longer match: fall back to the saved original questions
    saved = REV / "original_questions.json"
    if saved.exists():
        originals = {**json.loads(saved.read_text()), **originals}
    else:
        saved.write_text(json.dumps({k: v for k, v in originals.items() if k in rulings}, indent=1))
    all_log: list[dict] = []
    for f in sorted(EVAL.glob("*.json")):
        new, log = apply_rulings(json.loads(f.read_text()), rulings, originals)
        f.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n")
        all_log += log
    log_path = REV / "changes.json"
    if (
        all_log or not log_path.exists()
    ):  # an empty re-run must not erase the record of earlier changes
        kept = {c["id"]: c for c in (json.loads(log_path.read_text()) if log_path.exists() else [])}
        kept.update({c["id"]: c for c in all_log})
        log_path.write_text(json.dumps(list(kept.values()), indent=1, ensure_ascii=False))
    print(
        f"applied {len(all_log)} changes:",
        {k: sum(c["do"] == k for c in all_log) for k in ("edit", "demote", "drop")},
    )


if __name__ == "__main__":
    main()
