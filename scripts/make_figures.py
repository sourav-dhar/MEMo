"""Regenerate assets/results.svg from a results.json (default: the v3c run).

Usage:  python scripts/make_figures.py [runs/eval/v3c/results.json]
"""

import json
import sys
from pathlib import Path

from memo.eval.figure import render_results_svg


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/eval/v3c/results.json")
    Path("assets/results.svg").write_text(render_results_svg(json.loads(src.read_text())))
    print(f"assets/results.svg written from {src}")


if __name__ == "__main__":
    main()
