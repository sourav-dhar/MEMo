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
