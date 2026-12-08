"""Draft eval v2 (docs/EVAL_V2.md): minimal-gold questions + verified-unanswerable questions.

Usage:  python scripts/draft_eval.py [--seed 7] [--pairs-per-topic 8]
Writes data/freshcorpus/eval_v2/<topic>.json (same schema as eval/, plus `context`).

DRAFTS: a person reviews every item (scripts/build_review.py --eval-dir ...) before it is used.
Every draft is mechanically filtered: minimal gold, no 6-gram copied from any document, no
near-copy of any training question or v1 eval question, and each unanswerable item must pass a
fail-closed check against the most relevant documents.
"""

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memo.clients import OpenAICompatClient
from memo.config import DRAFT_CAP, Config, generator_role
from memo.corpus import load_corpus
from memo.eval.bm25 import BM25
from memo.eval.draft import (
    gold_is_minimal,
    near_duplicate,
    ngram_leak,
    parse_items,
    verify_unanswerable,
)
from memo.eval.metrics import normalize_text
from memo.ledger import Ledger

ROOT = Path("data/freshcorpus")
TOPICS = ["manutd", "epl", "nvidia", "cricket", "ai"]

RULES = """Rules for every question:
- It must be fully self-contained: name people, clubs, companies and events explicitly; never "the article", "the document", "they".
- It asks for ONE specific fact. Do not copy sentences from the text; rephrase.
- The ANSWER is minimal: exactly what the question asks, at most 10 words, no extra facts.
- "context" is the one supporting sentence, kept for a human reviewer."""

ONE_HOP = (
    "From the document below write TWO questions, each answerable from this document alone.\n"
    + RULES
    + '\nReply with ONLY JSON: {{"items": [{{"question": "", "answer": "", "context": ""}}]}}\n\nDOCUMENT:\n{doc}'
)
TWO_HOP = (
    "Write ONE question that can only be answered by combining a fact from DOCUMENT A with a fact "
    "from DOCUMENT B (neither alone suffices).\n"
    + RULES
    + '\nReply with ONLY JSON: {{"items": [{{"question": "", "answer": "", "context": ""}}]}}\n\n'
    "DOCUMENT A:\n{a}\n\nDOCUMENT B:\n{b}"
)
UNANSWERABLE = (
    "Below are news documents on one topic. Write {n} questions about people, clubs, companies or "
    "events that APPEAR in them, whose answers are NOT stated, NOT implied, and NOT settled even as a "
    "negative (avoid yes/no questions and 'who was appointed' style questions where the text says a "
    "search is under way). Prefer a specific missing detail: a figure, date, name or outcome the text "
    "never gives.\n"
    'Reply with ONLY JSON: {{"items": [{{"question": "", "answer": "n/a", "why_unanswerable": ""}}]}}'
    "\n\nDOCUMENTS:\n{docs}"
)


def slug(doc_id: str) -> str:
    return doc_id.split("-", 2)[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pairs-per-topic", type=int, default=8)
    ap.add_argument("--unans-per-topic", type=int, default=6)
    ap.add_argument(
        "--extra-train",
        type=Path,
        nargs="*",
        default=[],
        help="more training files to check near-duplicates against (e.g. the diversity set)",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "eval_v2")
    args = ap.parse_args()

    cfg = Config.from_env()
    ledger = Ledger(cfg.runs_dir / "ledger.jsonl")
    llm = OpenAICompatClient(
        generator_role("claude-sonnet-5-5"),
        ledger,
        cfg.runs_dir / "cache.sqlite",
        kind="evaldraft",
        cap=DRAFT_CAP,
    )
    docs = {d.id: d for d in load_corpus(ROOT)}
    texts = {i: d.text for i, d in docs.items()}
    all_texts = list(texts.values())

    train_questions = []
    train_files = [
        f
        for f in (cfg.runs_dir / "train").glob("freshcorpus*.jsonl")
        if not f.name.endswith(".quarantined.jsonl")
    ] + list(args.extra_train)
    print("near-duplicate check against:", [str(f) for f in train_files])
    for f in train_files:
        for line in f.read_text().splitlines():
            train_questions.append(json.loads(line)["messages"][0]["content"])
    assert train_questions, "no training files found: cannot check near-duplicates"
    train_sets = [set(normalize_text(q).split()) for q in train_questions]
    v1 = [
        q["question"]
        for p in (ROOT / "eval").glob("*.json")
        for k in ("answerable", "unanswerable")
        for q in json.loads(p.read_text())[k]
    ]
    seen = {normalize_text(q) for q in v1}
    drops: dict[str, int] = defaultdict(int)

    def accept(item: dict, check_gold: bool = True) -> bool:
        q = item["question"]
        if normalize_text(q) in seen:
            drops["duplicate"] += 1
        elif check_gold and not gold_is_minimal(item["answer"]):
            drops["gold too long"] += 1
        elif ngram_leak(q, all_texts):
            drops["wording copied from a doc"] += 1
        elif near_duplicate(q, train_sets):
            drops["near-copy of a training question"] += 1
        else:
            seen.add(normalize_text(q))
            return True
        return False

    def ask(prompt: str) -> list[dict]:
        return parse_items(
            llm.complete([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=3000)
        )

    # ---- one-hop: two questions per document ----
    def one_hop(doc_id: str) -> list[tuple[str, dict]]:
        return [(doc_id, i) for i in ask(ONE_HOP.format(doc=docs[doc_id].text))]

    with ThreadPoolExecutor(max_workers=6) as pool:
        drafted = [x for batch in pool.map(one_hop, sorted(docs)) for x in batch]
    by_topic: dict[str, dict[str, list]] = {
        t: {"answerable": [], "unanswerable": []} for t in TOPICS
    }
    for doc_id, item in drafted:
        if accept(item):
            by_topic[doc_id.split("-")[0]]["answerable"].append(
                {**item, "hops": 1, "docs": [slug(doc_id)]}
            )

    # ---- two-hop: seeded pairs of related documents, spread across topics ----
    rng = random.Random(args.seed)
    for topic in TOPICS:
        ids = sorted(i for i in docs if i.startswith(topic + "-"))
        cands = [
            (a, b) for a in ids for b in ids if a < b and set(docs[a].topics) & set(docs[b].topics)
        ]
        rng.shuffle(cands)
        pairs = cands[: args.pairs_per_topic + 4]

        def two_hop(pair: tuple[str, str]) -> tuple[tuple[str, str], list[dict]]:
            a, b = pair
            return pair, ask(TWO_HOP.format(a=docs[a].text, b=docs[b].text))

        with ThreadPoolExecutor(max_workers=6) as pool:
            for (a, b), items in pool.map(two_hop, pairs):
                for item in items[:1]:
                    n = sum(x["hops"] == 2 for x in by_topic[topic]["answerable"])
                    if n < args.pairs_per_topic and accept(item):
                        by_topic[topic]["answerable"].append(
                            {**item, "hops": 2, "docs": [slug(a), slug(b)]}
                        )

    # ---- unanswerable: draft, then verify against the most relevant documents ----
    bm = BM25(texts)
    for topic in TOPICS:
        topic_docs = "\n\n".join(
            f"[{i}]\n{texts[i]}" for i in sorted(texts) if i.startswith(topic + "-")
        )[:60000]
        cands = ask(UNANSWERABLE.format(n=args.unans_per_topic * 3, docs=topic_docs))
        for item in cands:
            if len(by_topic[topic]["unanswerable"]) >= args.unans_per_topic:
                break
            if not accept(item, check_gold=False):
                continue
            ctx = "\n\n".join(f"[{i}]\n{texts[i]}" for i in bm.top(item["question"], k=6))
            if verify_unanswerable(llm, item["question"], ctx):
                by_topic[topic]["unanswerable"].append(
                    {
                        "question": item["question"],
                        "why_unanswerable": item.get("why_unanswerable", ""),
                    }
                )
            else:
                drops["unanswerable failed verification"] += 1

    args.out.mkdir(parents=True, exist_ok=True)
    for topic, data in by_topic.items():
        (args.out / f"{topic}.json").write_text(json.dumps(data, indent=2))
    n_a = sum(len(d["answerable"]) for d in by_topic.values())
    n_u = sum(len(d["unanswerable"]) for d in by_topic.values())
    print(f"eval_v2 drafted: {n_a} answerable, {n_u} unanswerable; dropped: {dict(drops)}")
    print(f"draft spend ${ledger.spent('evaldraft'):.2f}")


if __name__ == "__main__":
    main()
