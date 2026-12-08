"""Run the 5-step synthesis pipeline over a corpus directory.

Usage:
    python scripts/synthesize.py --corpus data/freshcorpus --out runs/synth/freshcorpus
"""

import argparse
from pathlib import Path

from memo.clients import OpenAICompatClient
from memo.config import SYNTH_CAP, Config, generator_role
from memo.corpus import load_corpus, topic_groups
from memo.ledger import Ledger
from memo.synth.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--variant",
        default="",
        help="extra instruction appended to generating prompts so this pass explores new angles",
    )
    parser.add_argument(
        "--model", help="generator model, e.g. claude-haiku-5-5 (default: GEN_* from .env)"
    )
    args = parser.parse_args()

    cfg = Config.from_env()
    ledger = Ledger(cfg.runs_dir / "ledger.jsonl")
    role = generator_role(args.model) if args.model else cfg.generator
    client = OpenAICompatClient(
        role,
        ledger,
        cache_path=cfg.runs_dir / "cache.sqlite",
        kind="synth",
        cap=SYNTH_CAP,
    )

    docs = load_corpus(args.corpus)
    groups = topic_groups(docs)
    print(f"{len(docs)} docs, {len(groups)} topic groups")
    stats = run_pipeline(
        client,
        docs,
        groups,
        out_dir=args.out,
        workers=args.workers,
        variant=args.variant,
        temperature=args.temperature,
    )
    print(f"done: {stats.total} pairs {stats.by_kind}; synth spend ${ledger.spent('synth'):.4f}")


if __name__ == "__main__":
    main()
