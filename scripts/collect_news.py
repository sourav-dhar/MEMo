"""Collect dated news articles per topic via Tavily into data/freshcorpus/raw/.

Usage:
    python scripts/collect_news.py            # all topics
    python scripts/collect_news.py manutd ai  # selected topics

Each topic gets data/freshcorpus/raw/<topic>.json: a list of
{title, url, published, source, content} records, deduplicated by URL.
These are SOURCE material only - the corpus docs are written from them
(and every claim stays attributable to its article URL).
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from memo.config import COLLECT_CAP, TAVILY_USD_PER_SEARCH
from memo.ledger import BudgetExceeded, Ledger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
load_dotenv(".env")
LEDGER = Ledger("runs/ledger.jsonl")
QUOTA_CODES = {401, 402, 429, 432, 433}  # auth/quota: stop, do not pretend the corpus is complete

TOPICS: dict[str, dict] = {
    "manutd": {
        "days": 60,
        "queries": [
            "Manchester United news",
            "Manchester United Pochettino manager",
            "Manchester United Jason Wilcox departure sporting director",
            "Manchester United Ratcliffe Glazer fan protest",
            "Manchester United Newcastle defeat relegation form",
            "Manchester United Champions League RB Leipzig",
            "Manchester United transfer January window targets",
            "Manchester United Bruno Fernandes comments",
        ],
    },
    "epl": {
        "days": 45,
        "queries": [
            "Premier League title race table",
            "Premier League relegation battle",
            "Premier League weekend results round-up",
            "Arsenal Manchester City Liverpool Premier League",
            "Chelsea Tottenham Premier League news",
            "Champions League matchday results English clubs",
        ],
    },
    "nvidia": {
        "days": 60,
        "queries": [
            "Nvidia Jensen Huang controversy",
            "Nvidia lawsuit trial court",
            "Nvidia earnings results",
            "Nvidia China export controls H20 H200",
            "Jensen Huang interview comments",
            "Nvidia antitrust investigation",
        ],
    },
    "cricket": {
        "days": 60,
        "queries": [
            "Gautam Gambhir controversy",
            "Gautam Gambhir head coach criticism",
            "India cricket team Test series result",
            "India cricket selection Kohli Rohit",
            "BCCI Gambhir future coach",
            "India vs South Africa cricket",
        ],
    },
    "ai": {
        "days": 60,
        "queries": [
            "new AI model release",
            "OpenAI announcement",
            "Anthropic Claude announcement",
            "Google Gemini release",
            "Qwen new model release",
            "Kimi Moonshot new model",
            "DeepSeek new model release",
            "Gemma open model release",
            "AI regulation news",
            "AI chip datacenter funding news",
        ],
    },
}


def search(query: str, days: int) -> list[dict]:
    body = json.dumps(
        {
            "api_key": os.environ["TAVILY_API_KEY"],
            "query": query,
            "topic": "news",
            "days": days,
            "max_results": 8,
            "search_depth": "advanced",
            "include_raw_content": "text",
        }
    ).encode()
    req = urllib.request.Request(
        "https://api.tavily.com/search", body, {"Content-Type": "application/json"}
    )
    with LEDGER.reserve("collect", TAVILY_USD_PER_SEARCH, COLLECT_CAP):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                results = json.load(resp).get("results", [])
        except urllib.error.HTTPError as exc:
            if exc.code in QUOTA_CODES:
                raise SystemExit(
                    f"Tavily refused the request (HTTP {exc.code}): key or quota problem"
                ) from exc
            raise
        LEDGER.record("collect", "tavily/search-advanced", TAVILY_USD_PER_SEARCH, {"query": query})
        return results


def main() -> None:
    wanted = sys.argv[1:] or list(TOPICS)
    out_dir = Path("data/freshcorpus/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    for topic in wanted:
        spec = TOPICS[topic]
        seen: dict[str, dict] = {}
        for q in spec["queries"]:
            try:
                results = search(q, spec["days"])
            except BudgetExceeded:
                raise
            except Exception as exc:  # transient network error: keep going, report
                print(f"  ! {topic}: {q!r} failed: {exc}")
                continue
            for r in results:
                url = r.get("url")
                if not url or url in seen:
                    continue
                text = (r.get("raw_content") or r.get("content") or "").strip()
                seen[url] = {
                    "title": r.get("title", ""),
                    "url": url,
                    "published": r.get("published_date") or "",
                    "source": urlparse(url).netloc.removeprefix("www."),
                    "content": text[:7000],
                    "query": q,
                }
        records = sorted(seen.values(), key=lambda x: x["published"], reverse=True)
        (out_dir / f"{topic}.json").write_text(json.dumps(records, indent=2))
        print(f"{topic}: {len(records)} articles")


if __name__ == "__main__":
    main()
