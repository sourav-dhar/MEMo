"""Ask the memory. A frozen executive interrogates a locally-loaded memory adapter.

Usage:
    python scripts/chat.py "Who replaced Jensen Huang as Nvidia CEO?"
    python scripts/chat.py                       # interactive
    python scripts/chat.py "..." --transcript runs/demo/q1.md

Executive = any OpenAI-compatible model from EXEC_* in .env (Gemini free tier by
default; set EXEC_* to Claude/Qwen/etc. to swap). Memory = LoRA adapter on disk.
Needs the `local` extra:  uv pip install -e ".[local]"
"""

import argparse
from pathlib import Path

from memo.clients import OpenAICompatClient
from memo.config import EVAL_CAP, Config
from memo.executive.protocol import run_protocol
from memo.executive.render import render_markdown, render_text
from memo.ledger import Ledger
from memo.memory.infer import LocalMemory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--adapter", type=Path, default=Path("runs/train/freshcorpus"))
    parser.add_argument("--transcript", type=Path)
    args = parser.parse_args()

    cfg = Config.from_env()
    ledger = Ledger(cfg.runs_dir / "ledger.jsonl")
    executive = OpenAICompatClient(
        cfg.executive, ledger, cfg.runs_dir / "cache.sqlite", kind="eval", cap=EVAL_CAP
    )
    print(f"loading memory from {args.adapter} ...")
    memory = LocalMemory(args.adapter)
    print(f"executive: {cfg.executive.model}\n")

    def ask(q: str) -> None:
        t = run_protocol(executive, memory, q)
        print(render_text(t))
        if args.transcript:
            args.transcript.parent.mkdir(parents=True, exist_ok=True)
            args.transcript.write_text(render_markdown(t))

    if args.question:
        ask(args.question)
        return
    while True:
        try:
            q = input("ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            ask(q)


if __name__ == "__main__":
    main()
