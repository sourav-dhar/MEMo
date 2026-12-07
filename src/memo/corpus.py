"""Corpus loading, chunking, and honest corpus-only topic groups.

`topic_groups` deliberately takes only documents — never evaluation
questions — so step 5 grouping stays deployable (docs/DESIGN.md,
novel contribution 1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Doc:
    id: str
    title: str
    text: str
    topics: list[str]


def _parse_frontmatter(raw: str) -> tuple[dict, str]:
    match = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", raw, re.S)
    if not match:
        return {}, raw
    meta: dict = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [v.strip() for v in value[1:-1].split(",") if v.strip()]
        else:
            meta[key.strip()] = value
    return meta, match.group(2).strip()


def load_corpus(dir: Path) -> list[Doc]:
    docs = []
    for path in sorted(Path(dir).glob("*.md")):
        meta, body = _parse_frontmatter(path.read_text())
        docs.append(
            Doc(
                id=path.stem,
                title=meta.get("title", path.stem),
                text=body,
                topics=meta.get("topics", []),
            )
        )
    return docs


def chunk(doc: Doc, max_chars: int = 6000) -> list[str]:
    """Split on paragraph boundaries, packing paragraphs up to max_chars."""
    paragraphs = [p.strip() for p in doc.text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        candidate = f"{current}\n\n{p}" if current else p
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = p
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def topic_groups(docs: list[Doc]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for doc in docs:
        for topic in doc.topics:
            groups.setdefault(topic, []).append(doc.id)
    return groups
