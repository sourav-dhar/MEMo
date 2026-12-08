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
