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
import json
from pathlib import Path

from memo.clients import OpenAICompatClient
from memo.config import EVAL_CAP, JUDGE_CAP, Config, generator_role
from memo.corpus import load_corpus
from memo.eval.items import load_items
from memo.eval.report import ORDER, build_results, render_markdown
from memo.eval.runner import audit_judgements, judge_all, run_predictions
from memo.eval.systems import ClosedBook, GoldDocs, MemoryAlone, ProtocolSystem, RagSystem
from memo.ledger import Ledger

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
    ap.add_argument("--note", default="", help="free text recorded in the results header")
    args = ap.parse_args()

    cfg = Config.from_env()
    ledger = Ledger(cfg.runs_dir / "ledger.jsonl")
    out = cfg.runs_dir / "eval" / args.name
    out.mkdir(parents=True, exist_ok=True)

    items = load_items(Path("data/freshcorpus/eval"))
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
    predictions = run_predictions(systems, items, out)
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
    }
    if args.note:
        meta["note"] = args.note
    results = build_results(items, predictions, verdicts, audit=audit, meta=meta)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=list))
    (out / "results.md").write_text(render_markdown(results))
    print(render_markdown(results))


if __name__ == "__main__":
    main()
