from pathlib import Path

from memo.corpus import Doc, chunk, load_corpus, topic_groups

DOC_MD = """---
title: The Qwen3 Release
topics: [qwen, releases]
---
Alibaba released Qwen3 in two sizes.

The smaller model targets edge devices.
"""


def write_doc(dir: Path, name: str, title: str, topics: str, body: str) -> None:
    dir.mkdir(parents=True, exist_ok=True)
    (dir / name).write_text(f"---\ntitle: {title}\ntopics: [{topics}]\n---\n{body}\n")


def test_load_corpus_parses_frontmatter(tmp_path):
    (tmp_path / "a.md").write_text(DOC_MD)
    docs = load_corpus(tmp_path)

    assert len(docs) == 1
    assert docs[0].id == "a"
    assert docs[0].title == "The Qwen3 Release"
    assert docs[0].topics == ["qwen", "releases"]
    assert "Alibaba released Qwen3" in docs[0].text
    assert "---" not in docs[0].text


def test_chunk_respects_paragraphs():
    doc = Doc(id="d", title="t", text="para one.\n\npara two.\n\npara three.", topics=[])
    chunks = chunk(doc, max_chars=22)

    assert all("\n\n" not in c or len(c) <= 22 for c in chunks)
    joined = " ".join(chunks)
    assert "para one." in joined and "para three." in joined


def test_chunk_under_limit():
    doc = Doc(id="d", title="t", text="short text", topics=[])
    assert chunk(doc, max_chars=6000) == ["short text"]


def test_topic_groups_from_frontmatter_only(tmp_path):
    write_doc(tmp_path, "a.md", "A", "qwen, releases", "x")
    write_doc(tmp_path, "b.md", "B", "qwen", "y")
    write_doc(tmp_path, "c.md", "C", "agents", "z")
    docs = load_corpus(tmp_path)

    groups = topic_groups(docs)
    assert groups["qwen"] == ["a", "b"]
    assert groups["agents"] == ["c"]
    assert groups["releases"] == ["a"]


# ---- the real FreshCorpus: guarantees that must survive any future edit ----

import json as _json
import re as _re

FRESH = Path(__file__).resolve().parent.parent / "data" / "freshcorpus"


def _words(s: str) -> list[str]:
    return _re.findall(r"[a-z0-9']+", s.lower())


def test_freshcorpus_loads_and_groups():
    docs = load_corpus(FRESH)
    assert len(docs) >= 50
    assert all(d.title and len(d.topics) >= 2 for d in docs)
    groups = topic_groups(docs)
    shared = [t for t, ids in groups.items() if len(ids) >= 3]
    assert len(shared) >= 8, "step 5 needs real cross-document links"


def test_freshcorpus_eval_sets_are_well_formed_and_do_not_leak():
    docs = {d.id: d.text for d in load_corpus(FRESH)}
    corpus_words = {i: " " + " ".join(_words(t)) + " " for i, t in docs.items()}
    answerable = 0
    for path in sorted((FRESH / "eval").glob("*.json")):
        data = _json.loads(path.read_text())
        assert len(data["unanswerable"]) >= 3, path.name
        for q in data["answerable"]:
            answerable += 1
            assert q["answer"] and q["docs"], q["question"]
            qw = _words(q["question"])
            for i in range(max(0, len(qw) - 5)):
                gram = " " + " ".join(qw[i : i + 6]) + " "
                assert not any(gram in t for t in corpus_words.values()), (
                    f"eval question leaks verbatim: {q['question']!r}"
                )
    assert answerable >= 30
