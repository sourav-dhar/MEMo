"""Draft FreshCorpus docs + eval sets from collected articles with Claude.

Usage:
    python scripts/draft_corpus.py manutd epl nvidia cricket ai

Reads  data/freshcorpus/raw/<topic>.json  (see collect_news.py)
Writes data/freshcorpus/<topic>-NN-<slug>.md  and  data/freshcorpus/eval/<topic>.json

DRAFTS ONLY: every output is reviewed by a human before commit. All calls go
through the cached, ledgered client (kind="corpus", capped).
"""

import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

from memo.clients import OpenAICompatClient
from memo.config import RoleConfig
from memo.ledger import Ledger

load_dotenv(".env")

MODEL = "claude-sonnet-5-5"
CAP = 6.0  # USD hard stop for corpus drafting
SOCIAL = {"youtube.com", "facebook.com", "instagram.com", "tiktok.com", "x.com", "twitter.com"}
DOC_TARGET = {"manutd": 12, "epl": 9, "nvidia": 12, "cricket": 9, "ai": 14}
MAX_ARTICLES = 24
MAX_CHARS = 3800

SYSTEM = (
    "You write factual corpus documents from supplied news articles, strictly following "
    "the rules below. You never use outside knowledge.\n\n"
    + Path("docs/FRESHCORPUS_RULES.md").read_text()
)

PROMPT = """TOPIC: {topic}
Write exactly {n} corpus documents plus the eval set, using ONLY the articles below.
Skip an article if it adds nothing; never invent. Today is 2026-12-08.

Respond with ONLY one JSON object:
{{"docs": [{{"slug": "kebab-case", "title": "...", "topics": ["a","b"], "date": "YYYY-MM-DD",
            "source": "https://...", "body": "250-450 words of prose"}}],
 "eval": {{"answerable": [{{"question": "", "answer": "", "hops": 1, "docs": ["slug"]}}],
           "unanswerable": [{{"question": "", "why_unanswerable": ""}}]}},
 "unsure": ["any claim you were not certain about"]}}

ARTICLES:
{articles}"""


def pick_articles(topic: str) -> list[dict]:
    recs = json.loads(Path(f"data/freshcorpus/raw/{topic}.json").read_text())
    good = []
    for r in recs:
        host = r["source"]
        if host in SOCIAL or host.endswith("reddit.com") and topic != "manutd":
            continue
        if len(r["content"]) < 600:
            continue
        good.append(r)
    return good[:MAX_ARTICLES]


def extract_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


def main() -> None:
    topics = sys.argv[1:] or list(DOC_TARGET)
    ledger = Ledger("runs/ledger.jsonl")
    client = OpenAICompatClient(
        RoleConfig("https://api.anthropic.com/v1", os.environ["ANTHROPIC_API_KEY"], MODEL),
        ledger,
        cache_path="runs/cache.sqlite",
        kind="corpus",
        cap=CAP,
        extra_body={
            "thinking": {"type": "between_tools"}
        },  # Sonnet 5.5 otherwise burns max_tokens on hidden reasoning
    )
    out_dir = Path("data/freshcorpus")
    (out_dir / "eval").mkdir(parents=True, exist_ok=True)
    for topic in topics:
        arts = pick_articles(topic)
        blob = "\n\n".join(
            f"[{i}] {a['source']} | {a['published'][:16]} | {a['title']}\nURL: {a['url']}\n{a['content'][:MAX_CHARS]}"
            for i, a in enumerate(arts, 1)
        )
        prompt = PROMPT.format(topic=topic, n=DOC_TARGET[topic], articles=blob)
        text = client.complete(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=16000,
        )
        data = extract_json(text)
        for i, d in enumerate(data["docs"], 1):
            slug = re.sub(r"[^a-z0-9-]+", "-", d["slug"].lower()).strip("-")
            front = (
                f"---\ntitle: {d['title']}\ntopics: [{', '.join(d['topics'])}]\n"
                f"date: {d['date']}\nsource: {d['source']}\n---\n"
            )
            (out_dir / f"{topic}-{i:02d}-{slug}.md").write_text(front + d["body"].strip() + "\n")
        (out_dir / "eval" / f"{topic}.json").write_text(json.dumps(data["eval"], indent=2))
        print(
            f"{topic}: {len(data['docs'])} docs from {len(arts)} articles; unsure: {data.get('unsure')}"
        )
    print(f"corpus spend ${ledger.spent('corpus'):.3f}")


if __name__ == "__main__":
    main()
