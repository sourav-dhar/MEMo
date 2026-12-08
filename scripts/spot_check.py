"""Sample reflection pairs about real people for a human attribution check.

Usage:  python scripts/spot_check.py [--n 30] [--seed 7]  ->  review/spotcheck.md

Draws pairs that mention the storylines with the highest defamation risk (Nvidia / Jensen
Huang, Gautam Gambhir) and prints each with the audit's verdict, so a person can judge:
"does this answer state an allegation as fact?"  review/ is gitignored.
"""

import argparse
import json
import random
import re
from pathlib import Path

from memo.synth.audit import find_unattributed
from memo.synth.schemas import QAPair

PEOPLE = re.compile(r"Jensen Huang|Alice Huang|Huang|Gambhir|Wassan|Azharuddin", re.I)
CONDUCT = re.compile(
    r"accus\w*|alleg\w*|affair|spy|espionage|smuggl\w*|bull\w*|scandal|resign\w*|testif\w*|"
    r"critici\w*|controvers\w*|investigat\w*|lawsuit|antitrust",
    re.I,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, default=Path("runs/synth/freshcorpus/pairs.jsonl"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rows = [QAPair(**json.loads(line)) for line in args.pairs.read_text().splitlines()]
    pool = [
        p
        for p in rows
        if PEOPLE.search(p.question + p.answer) and CONDUCT.search(p.question + p.answer)
    ]
    random.Random(args.seed).shuffle(pool)
    sample = pool[: args.n]
    flagged = {id(p) for p in find_unattributed(sample)}

    out = [
        f"# Attribution spot-check ({len(sample)} of {len(pool)} conduct-related pairs about named people)\n",
        "For each pair ask: **does the ANSWER state an allegation, accusation or criticism as established fact, "
        "with no source?** Mark ❌ if so.\n",
    ]
    for i, p in enumerate(sample, 1):
        out.append(f"### {i}. {'🚩 audit-flagged' if id(p) in flagged else 'audit-clean'}\n")
        out.append(
            f"**Q:** {p.question}\n\n**A:** {p.answer}\n\n- [ ] ok  - [ ] ❌ states allegation as fact\n"
        )
    Path("review").mkdir(exist_ok=True)
    Path("review/spotcheck.md").write_text("\n".join(out))
    print(
        f"review/spotcheck.md written: {len(sample)} pairs ({len(flagged)} audit-flagged) from a pool of {len(pool)}"
    )


if __name__ == "__main__":
    main()
