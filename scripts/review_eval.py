"""Two independent model reviewers over every eval-v2 item (docs/EVAL_V2_REVIEW.md).

Usage:  python scripts/review_eval.py [--eval-dir data/freshcorpus/eval_v2]

Reviewers (families other than the Sonnet drafter): OpenAI gpt-5.2 and Google gemini-3.1-pro-preview.
Each sees only the question, the proposed answer and documents - blind to the drafter's notes and to
each other. Rows are appended to <out>/<reviewer>.jsonl and the run is resumable.
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import openai

from memo.clients import OpenAICompatClient
from memo.config import EVALREVIEW_CAP, Config, generator_role
from memo.corpus import load_corpus
from memo.eval.bm25 import BM25
from memo.eval.items import EvalItem, load_items
from memo.eval.review import review_answerable, review_unanswerable
from memo.eval.systems import resolve_docs
from memo.ledger import Ledger

REVIEWERS = ["gpt-5.2", "gemini-3.1-pro-preview"]
ROOT = Path("data/freshcorpus")


def label(docs: dict[str, str], ids: list[str]) -> str:
    return "\n\n".join(f"[{i}]\n{docs[i]}" for i in ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "eval_v2")
    ap.add_argument("--out", type=Path, default=ROOT / "eval_v2_review")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = Config.from_env()
    ledger = Ledger(cfg.runs_dir / "ledger.jsonl")
    docs = {d.id: d.text for d in load_corpus(ROOT)}
    bm = BM25(docs)
    items = load_items(args.eval_dir)
    args.out.mkdir(parents=True, exist_ok=True)

    def docs_for(item: EvalItem) -> str:
        if item.kind == "answerable":
            cited = resolve_docs(item.docs, docs)
            # a few other same-topic documents let the reviewer spot a conflicting or alternative answer
            others = [
                d
                for d in bm.top(item.question, 8)
                if d.startswith(item.topic + "-") and d not in cited
            ][:3]
            return (
                label(docs, cited)
                + "\n\n(Other documents on the same topic, for checking conflicts:)\n\n"
                + label(docs, others)
            )
        topic_ids = sorted(d for d in docs if d.startswith(item.topic + "-"))
        text = label(docs, topic_ids)[:70000]
        extra = [d for d in bm.top(item.question, 6) if not d.startswith(item.topic + "-")][:3]
        return text + "\n\n(Related documents from other topics:)\n\n" + label(docs, extra)

    def run(model: str) -> None:
        client = OpenAICompatClient(
            generator_role(model),
            ledger,
            cfg.runs_dir / "cache.sqlite",
            kind="evalreview",
            cap=EVALREVIEW_CAP,
        )
        path = args.out / f"{model}.jsonl"
        done = (
            {json.loads(line)["id"] for line in path.read_text().splitlines()}
            if path.exists()
            else set()
        )
        lock = threading.Lock()

        def one(item: EvalItem) -> None:
            ctx = docs_for(item)
            for attempt in range(
                6
            ):  # a rate limit is expected on preview models: back off, never skip
                try:
                    if item.kind == "answerable":
                        r = review_answerable(client, item.question, item.gold, item.hops, ctx)
                    else:
                        r = review_unanswerable(client, item.question, ctx)
                    break
                except openai.RateLimitError:
                    time.sleep(20 * 2**attempt)
            else:
                raise RuntimeError(f"{model}: still rate-limited after 6 attempts on {item.id}")
            row = {
                "id": item.id,
                "topic": item.topic,
                "kind": item.kind,
                "question": item.question,
                "answer": item.gold,
                "hops": item.hops,
                "reviewer": model,
                **r,
            }
            with lock, path.open("a") as f:
                f.write(json.dumps(row) + "\n")

        todo = [i for i in items if i.id not in done]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(one, todo))
        print(
            f"{model}: reviewed {len(todo)} items (spend so far ${ledger.spent('evalreview'):.2f})"
        )

    with ThreadPoolExecutor(max_workers=len(REVIEWERS)) as pool:
        list(pool.map(run, REVIEWERS))


if __name__ == "__main__":
    main()
