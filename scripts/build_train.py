"""Build the memory training file from reflection pairs.

Always excludes every FreshCorpus eval question (answerable and unanswerable), quarantines
unattributed allegations about named people for human review, and writes a manifest that
scripts/train_modal.py verifies before spending any GPU money.

Usage:
    python scripts/build_train.py [--pairs runs/synth/freshcorpus/pairs.jsonl [more.jsonl ...]]
                                  [--out runs/train/freshcorpus.jsonl]
"""

import argparse
import json
from pathlib import Path

from memo.memory.data import build_training_set

EVAL_DIR = Path("data/freshcorpus/eval")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pairs",
        type=Path,
        nargs="+",
        default=[Path("runs/synth/freshcorpus/pairs.jsonl")],
        help="one or more reflection pair files; merged and deduplicated",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/train/freshcorpus.jsonl"))
    args = parser.parse_args()
    report = build_training_set(args.pairs, args.out, EVAL_DIR)
    print(json.dumps(report, indent=2))
    if report["quarantined"]:
        print(f"review quarantined pairs: {args.out.with_suffix('.quarantined.jsonl')}")


if __name__ == "__main__":
    main()
