"""Train-set recall probe for a memory adapter (see memo.eval.recall).

Usage:  python scripts/probe_recall.py runs/train/freshcorpus_v3a [--n 40]
"""

import argparse
import json
from pathlib import Path

from memo.eval.recall import recall_report
from memo.memory.infer import LocalMemory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--train", type=Path, default=Path("runs/train/freshcorpus.jsonl"))
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    memory = LocalMemory(args.adapter)
    report = recall_report(
        args.train,
        lambda q: memory.complete(
            [{"role": "user", "content": q}], temperature=0.1, max_tokens=200
        ),
        n=args.n,
    )
    out = args.adapter / "recall.json"
    out.write_text(json.dumps(report, indent=2))
    print(
        f"{args.adapter.name}: near-verbatim {report['near_verbatim']}/{report['n']} "
        f"({report['near_verbatim_rate']:.0%}), loose {report['loose']}/{report['n']}, "
        f"mean overlap {report['mean_overlap']:.2f}"
    )


if __name__ == "__main__":
    main()
