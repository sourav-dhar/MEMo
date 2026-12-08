"""Run the evaluation harness (docs/EVAL_RUBRIC.md) against a trained memory adapter.

Usage:
    python scripts/run_eval.py --adapter runs/train/freshcorpus_v2 --name v2
    python scripts/run_eval.py --name v2 --systems closed_book bm25_rag gold_docs   # no GPU/adapter
    python scripts/run_eval.py --name v2 --skip-judge                                # predictions only

Everything is resumable: predictions, verdicts and the audit sample are appended to
runs/eval/<name>/ as they are produced. Paid calls are cached, ledgered and capped.
"""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from memo.clients import OpenAICompatClient
from memo.config import EVAL_CAP, JUDGE_CAP, Config, generator_role
from memo.corpus import load_corpus
from memo.eval.items import load_items
from memo.eval.judge import JUDGE_MAX_TOKENS
from memo.eval.report import ORDER, build_results, render_markdown
from memo.eval.runner import audit_judgements, judge_all, run_predictions
from memo.eval.systems import (
    ANSWER_TEMPERATURE,
    ClosedBook,
    GoldDocs,
    MemoryAlone,
    ProtocolSystem,
    RagSystem,
)
from memo.ledger import Ledger


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


NEEDS_MEMORY = {"memory_alone", "single_turn", "full_protocol"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name -> runs/eval/<name>/")
    ap.add_argument("--adapter", type=Path, default=Path("runs/train/freshcorpus_v2"))
    ap.add_argument("--systems", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--judge", default="claude-sonnet-5-5")
    ap.add_argument("--audit-judge", default="claude-opus-5-5")
    ap.add_argument("--audit-n", type=int, default=30)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--adopt-existing",
        action="store_true",
        help="vouch for predictions written before fingerprinting existed",
    )
    ap.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("data/freshcorpus/eval"),
        help="eval set: data/freshcorpus/eval (v1, frozen) or data/freshcorpus/eval_v2",
    )
    ap.add_argument("--note", default="", help="free text recorded in the results header")
    args = ap.parse_args()

    cfg = Config.from_env()
    ledger = Ledger(cfg.runs_dir / "ledger.jsonl")
    out = cfg.runs_dir / "eval" / args.name
    out.mkdir(parents=True, exist_ok=True)

    items = load_items(args.eval_dir)
    docs = {d.id: d.text for d in load_corpus(Path("data/freshcorpus"))}
    executive = OpenAICompatClient(
        cfg.executive, ledger, cfg.runs_dir / "cache.sqlite", kind="eval", cap=EVAL_CAP
    )

    memory = None
    if NEEDS_MEMORY & set(args.systems):
        from memo.memory.infer import LocalMemory

        print(f"loading memory adapter {args.adapter} ...")
        memory = LocalMemory(args.adapter)

    factories = {
        "closed_book": lambda: ClosedBook(executive),
        "bm25_rag": lambda: RagSystem(executive, docs, k=5),
        "gold_docs": lambda: GoldDocs(executive, docs, k=5),
        "memory_alone": lambda: MemoryAlone(memory),
        "single_turn": lambda: ProtocolSystem(executive, memory, entity_budget=0, answer_budget=0),
        "full_protocol": lambda: ProtocolSystem(executive, memory),
    }
    systems = [factories[n]() for n in ORDER if n in args.systems]
    n_ans = sum(i.kind == "answerable" for i in items)
    print(f"{len(items)} items ({n_ans} answerable) x {len(systems)} systems")
    before = {k: ledger.spent(k) for k in ("eval", "judge")}
    items_sha = hashlib.sha256(
        json.dumps([(i.id, i.question, i.gold) for i in items]).encode()
    ).hexdigest()[:12]
    adapter_sha = _file_sha(args.adapter / "adapter_model.safetensors") if memory else "n/a"
    base = f"items={items_sha}|executive={cfg.executive.model}|exec_T={ANSWER_TEMPERATURE}"
    fingerprints = {
        s.name: base + (f"|adapter={adapter_sha}|mem_T=0.1" if s.name in NEEDS_MEMORY else "")
        for s in systems
    }
    predictions = run_predictions(
        systems, items, out, fingerprints=fingerprints, adopt=args.adopt_existing
    )
    if args.skip_judge:
        print("predictions written; judging skipped")
        return

    judge = OpenAICompatClient(
        generator_role(args.judge),
        ledger,
        cfg.runs_dir / "cache.sqlite",
        kind="judge",
        cap=JUDGE_CAP,
    )
    verdicts = judge_all(predictions, items, judge, out, seed=args.seed)
    audit = None
    if args.audit_judge and args.audit_n:
        auditor = OpenAICompatClient(
            generator_role(args.audit_judge),
            ledger,
            cfg.runs_dir / "cache.sqlite",
            kind="judge",
            cap=JUDGE_CAP,
        )
        audit = audit_judgements(
            predictions, items, verdicts, auditor, out, n=args.audit_n, seed=args.seed
        )

    spent = {k: round(ledger.spent(k) - before[k], 3) for k in before}
    meta = {
        "date": dt.date.today().isoformat(),
        "executive": cfg.executive.model,
        "memory": str(args.adapter) if memory else "n/a",
        "judge": args.judge,
        "audit judge": args.audit_judge,
        "spend (USD)": spent,
        "adapter sha": adapter_sha,
        "decoding": (
            f"executive T={ANSWER_TEMPERATURE} max 500 tok; memory T=0.1 max 200 tok; "
            f"protocol T per paper Table 14; judge max {JUDGE_MAX_TOKENS} tok, T 0.0 then 0.3"
        ),
    }
    if args.note:
        meta["note"] = args.note
    results = build_results(items, predictions, verdicts, audit=audit, meta=meta)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=list))
    (out / "results.md").write_text(render_markdown(results))
    print(render_markdown(results))


if __name__ == "__main__":
    main()
