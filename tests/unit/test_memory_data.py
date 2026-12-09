import json

from memo.memory.data import build_training_file, mask_labels


def write_pairs(path, pairs):
    with path.open("w") as f:
        for q, a, k in pairs:
            f.write(json.dumps({"question": q, "answer": a, "kind": k}) + "\n")


def test_dedupe_and_eval_exclusion(tmp_path):
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(
        pairs_path,
        [
            ("Who released Qwen3?", "Alibaba.", "direct"),
            ("Who released Qwen3?", "Alibaba did.", "merged"),  # exact dup question
            ("who released qwen3 ?", "Alibaba.", "entity"),  # normalized dup
            ("Who released Gemma-3?", "Google.", "direct"),
            ("What is the capital of France?", "Paris.", "direct"),  # in eval set
        ],
    )
    out = tmp_path / "train.jsonl"
    n = build_training_file(pairs_path, out, eval_questions=["What is the capital of France?"])

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    questions = [r["messages"][0]["content"] for r in rows]
    assert n == len(rows) == 2
    assert "Who released Qwen3?" in questions
    assert "Who released Gemma-3?" in questions
    assert all("France" not in q for q in questions)


def test_chat_jsonl_shape(tmp_path):
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(pairs_path, [("q?", "a.", "direct")])
    out = tmp_path / "train.jsonl"
    build_training_file(pairs_path, out, eval_questions=[])

    row = json.loads(out.read_text().splitlines()[0])
    assert row["messages"][0] == {"role": "user", "content": "q?"}
    assert row["messages"][1] == {"role": "assistant", "content": "a."}


def test_mask_boundary_exact():
    input_ids = [101, 7, 8, 9, 200, 10, 11, 102]
    labels = mask_labels(input_ids, assistant_start=5)

    assert labels[:5] == [-100] * 5
    assert labels[5:] == [10, 11, 102]
    assert len(labels) == len(input_ids)


# ---- review findings: trainer used untested inline masking; eval exclusion was not wired ----

import pytest  # noqa: E402

from memo.memory.data import (  # noqa: E402
    build_training_set,
    encode_example,
    eval_fingerprint,
    load_eval_questions,
    verify_manifest,
)


class StubTokenizer:
    """Template mimicking Qwen: <u> question </u> then <a> answer </a>; same prefix rule."""

    SYS = [900, 901]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = list(self.SYS)
        for m in messages:
            body = [ord(c) for c in m["content"]]
            ids += ([1] + body + [2]) if m["role"] == "user" else ([3] + body + [4])
        if add_generation_prompt:
            ids += [3]  # the assistant header opens the answer
        return ids


def test_encode_example_masks_exactly_the_prompt():
    tok = StubTokenizer()
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    ex = encode_example(tok, msgs)

    prompt_len = len(tok.apply_chat_template(msgs[:1], add_generation_prompt=True))
    assert ex["labels"][:prompt_len] == [-100] * prompt_len
    assert ex["labels"][prompt_len:] == ex["input_ids"][prompt_len:]
    assert any(label != -100 for label in ex["labels"])


def test_encode_example_rejects_templates_whose_prompt_is_not_a_prefix():
    class Bad(StubTokenizer):
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
            ids = super().apply_chat_template(messages, tokenize, add_generation_prompt)
            return [777, *ids] if len(messages) > 1 else ids  # full conversation differs up front

    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    with pytest.raises(ValueError, match="prefix"):
        encode_example(Bad(), msgs)


def test_encode_example_truncation_never_leaves_zero_answer_tokens():
    msgs = [{"role": "user", "content": "q" * 50}, {"role": "assistant", "content": "a"}]
    with pytest.raises(ValueError, match="answer"):
        encode_example(StubTokenizer(), msgs, max_len=20)  # cuts the answer away entirely


def test_eval_questions_load_from_every_eval_file_including_unanswerable(tmp_path):
    (tmp_path / "t.json").write_text(
        json.dumps(
            {
                "answerable": [{"question": "A?", "answer": "a", "docs": ["x"]}],
                "unanswerable": [{"question": "B?", "why_unanswerable": "w"}],
            }
        )
    )
    assert sorted(load_eval_questions(tmp_path)) == ["A?", "B?"]


def test_build_training_set_writes_manifest_and_quarantines_unattributed(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    write_pairs(
        pairs,
        [
            ("Who makes Alpha?", "Acme.", "direct"),
            ("What was Jensen Huang accused of?", "He was accused of smuggling.", "direct"),
            ("Held out question?", "x", "direct"),
        ],
    )
    evaldir = tmp_path / "eval"
    evaldir.mkdir()
    (evaldir / "t.json").write_text(
        json.dumps(
            {
                "answerable": [{"question": "Held out question?", "answer": "x", "docs": ["d"]}],
                "unanswerable": [],
            }
        )
    )
    out = tmp_path / "train.jsonl"
    report = build_training_set(pairs, out, evaldir)

    assert report["rows"] == 1 and report["quarantined"] == 1 and report["eval_excluded"] == 1
    assert (tmp_path / "train.quarantined.jsonl").exists()
    verify_manifest(out, evaldir)  # passes against the same eval set

    (evaldir / "t.json").write_text(json.dumps({"answerable": [], "unanswerable": []}))
    with pytest.raises(ValueError, match="eval"):
        verify_manifest(out, evaldir)  # eval set changed since the file was built


def test_verify_manifest_refuses_a_training_file_without_one(tmp_path):
    (tmp_path / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="manifest"):
        verify_manifest(tmp_path / "train.jsonl", tmp_path)


def test_eval_fingerprint_is_order_and_case_insensitive():
    assert eval_fingerprint(["B?", "a?"]) == eval_fingerprint(["A?", "b?"])


def test_manifest_detects_a_training_file_edited_after_the_build(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    write_pairs(pairs, [("Who makes Alpha?", "Acme.", "direct")])
    evaldir = tmp_path / "eval"
    evaldir.mkdir()
    (evaldir / "t.json").write_text(json.dumps({"answerable": [], "unanswerable": []}))
    out = tmp_path / "train.jsonl"
    build_training_set(pairs, out, evaldir)
    verify_manifest(out, evaldir)

    with out.open("a") as f:  # someone appends a held-out-looking row by hand
        f.write(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "x"},
                        {"role": "assistant", "content": "y"},
                    ]
                }
            )
            + "\n"
        )
    with pytest.raises(ValueError, match="changed"):
        verify_manifest(out, evaldir)


# ---- experiment #20: more synthesis passes -> more chances of a near-copy of an eval question ----


def test_near_duplicates_of_eval_questions_are_excluded_from_training(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    write_pairs(
        pairs,
        [
            # 11 of 12 content tokens shared with the eval question below: a near-copy
            (
                "What did Nvidia name its first board chair on 12 November?",
                "Harvey C. Jones.",
                "direct",
            ),
            (
                "Who is Nvidia's board chair?",
                "Harvey C. Jones.",
                "direct",
            ),  # a genuinely different ask
        ],
    )
    evaldir = tmp_path / "eval"
    evaldir.mkdir()
    (evaldir / "t.json").write_text(
        json.dumps(
            {
                "answerable": [
                    {
                        "question": "What did Nvidia name its first board chair on 12 November 2026?",
                        "answer": "Harvey C. Jones",
                        "docs": ["x"],
                    }
                ],
                "unanswerable": [],
            }
        )
    )
    report = build_training_set(pairs, tmp_path / "train.jsonl", evaldir)
    assert report["near_duplicate_excluded"] == 1 and report["rows"] == 1
    kept = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])
    assert kept["messages"][0]["content"] == "Who is Nvidia's board chair?"


def test_build_training_set_merges_several_pair_files_and_dedupes_across_them(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_pairs(
        a, [("Who makes Alpha?", "Acme.", "direct"), ("When did Alpha launch?", "March.", "direct")]
    )
    write_pairs(
        b,
        [
            ("who makes alpha ?", "Acme Corp.", "direct"),
            ("Where is Acme based?", "Oslo.", "direct"),
        ],
    )
    evaldir = tmp_path / "eval"
    evaldir.mkdir()
    (evaldir / "t.json").write_text(json.dumps({"answerable": [], "unanswerable": []}))

    report = build_training_set([a, b], tmp_path / "train.jsonl", evaldir)
    assert report["rows"] == 3 and report["duplicates"] == 1
    assert report["sources"] == 2


# ---- eval v2: future training sets must exclude questions from EVERY eval directory ----


def test_eval_questions_load_from_multiple_directories(tmp_path):
    a, b = tmp_path / "eval", tmp_path / "eval_v2"
    a.mkdir()
    b.mkdir()
    (a / "t.json").write_text(
        json.dumps(
            {"answerable": [{"question": "A1?", "answer": "x", "docs": []}], "unanswerable": []}
        )
    )
    (b / "t.json").write_text(
        json.dumps(
            {
                "answerable": [{"question": "B1?", "answer": "y", "docs": []}],
                "unanswerable": [{"question": "B2?", "why_unanswerable": "n"}],
            }
        )
    )
    assert sorted(load_eval_questions([a, b])) == ["A1?", "B1?", "B2?"]
    assert load_eval_questions(a) == ["A1?"]  # a single directory still works


def test_training_set_excludes_v2_questions_and_manifest_tracks_both_sets(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    write_pairs(pairs, [("Held out in v2?", "x", "direct"), ("Kept question?", "y", "direct")])
    a, b = tmp_path / "eval", tmp_path / "eval_v2"
    for d in (a, b):
        d.mkdir()
    (a / "t.json").write_text(json.dumps({"answerable": [], "unanswerable": []}))
    (b / "t.json").write_text(
        json.dumps(
            {
                "answerable": [{"question": "Held out in v2?", "answer": "x", "docs": []}],
                "unanswerable": [],
            }
        )
    )
    out = tmp_path / "train.jsonl"
    report = build_training_set(pairs, out, [a, b])
    assert report["rows"] == 1 and report["eval_excluded"] == 1
    verify_manifest(out, [a, b])
    (b / "t.json").write_text(json.dumps({"answerable": [], "unanswerable": []}))
    with pytest.raises(ValueError, match="eval"):
        verify_manifest(out, [a, b])  # changing EITHER eval set invalidates the file
