"""Reflection pairs -> chat-format training JSONL, with eval exclusion
and answer-token-only label masking (paper §4.2)."""

from __future__ import annotations

import json
import re
from pathlib import Path


def _normalize(question: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()


def build_training_file(pairs_path: Path, out_path: Path, eval_questions: list[str]) -> int:
    """Write chat-format JSONL; dedupe normalized questions; exclude any
    question whose normalized form appears in the eval set. Returns row count."""
    excluded = {_normalize(q) for q in eval_questions}
    seen: set[str] = set()
    count = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as out:
        for line in Path(pairs_path).read_text().splitlines():
            pair = json.loads(line)
            key = _normalize(pair["question"])
            if key in seen or key in excluded:
                continue
            seen.add(key)
            row = {
                "messages": [
                    {"role": "user", "content": pair["question"]},
                    {"role": "assistant", "content": pair["answer"]},
                ]
            }
            out.write(json.dumps(row) + "\n")
            count += 1
    return count


def mask_labels(input_ids: list[int], assistant_start: int) -> list[int]:
    """Labels for answer-token-only loss: -100 strictly before assistant_start."""
    return [-100] * assistant_start + list(input_ids[assistant_start:])


# ---------------------------------------------------------------------------
# Training-set assembly with enforced eval exclusion, and trainer-side encoding.
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402

from memo.eval.metrics import normalize_text  # noqa: E402


def default_eval_dirs(root: Path = Path("data/freshcorpus")) -> list[Path]:
    """Every eval directory that exists: v1 and, once drafted, v2. Training sets must exclude all."""
    return [p for p in (Path(root) / "eval", Path(root) / "eval_v2") if p.is_dir()]


def load_eval_questions(eval_dir: Path | list[Path]) -> list[str]:
    """Every held-out question (answerable and unanswerable) across all eval files of one or
    several eval directories."""
    dirs = eval_dir if isinstance(eval_dir, list) else [eval_dir]
    questions: list[str] = []
    for directory in dirs:
        for path in sorted(Path(directory).glob("*.json")):
            data = json.loads(path.read_text())
            questions += [q["question"] for q in data.get("answerable", [])]
            questions += [q["question"] for q in data.get("unanswerable", [])]
    return questions


def eval_fingerprint(questions: list[str]) -> str:
    joined = "\n".join(sorted(_normalize(q) for q in questions))
    return hashlib.sha256(joined.encode()).hexdigest()


def _manifest_path(train_path: Path) -> Path:
    return Path(train_path).with_suffix(".manifest.json")


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


NEAR_DUPLICATE = 0.8  # token-overlap at or above this counts as the same question


def build_training_set(
    pairs_path: Path | list[Path], out_path: Path, eval_dir: Path | list[Path]
) -> dict:
    """Dedupe, exclude every held-out question, quarantine unattributed allegations,
    and write a manifest binding the file to the eval set it was filtered against."""
    from memo.synth.audit import find_unattributed
    from memo.synth.schemas import QAPair

    eval_questions = load_eval_questions(eval_dir)
    held_out = {_normalize(q) for q in eval_questions}
    eval_tokens = [set(normalize_text(q).split()) for q in eval_questions]
    seen: set[str] = set()
    kept: list[dict] = []
    quarantined: list[dict] = []
    excluded = dupes = near = 0
    sources = [Path(p) for p in (pairs_path if isinstance(pairs_path, list) else [pairs_path])]
    lines = [line for src in sources for line in src.read_text().splitlines()]
    for line in lines:
        pair = json.loads(line)
        key = _normalize(pair["question"])
        if key in held_out:
            excluded += 1
            continue
        if key in seen:
            dupes += 1
            continue
        q_tokens = set(normalize_text(pair["question"]).split())
        if any(_jaccard(q_tokens, e) >= NEAR_DUPLICATE for e in eval_tokens):
            near += 1  # a near-copy of a held-out question would leak its wording
            continue
        seen.add(key)
        if find_unattributed(
            [QAPair(pair["question"], pair["answer"], pair.get("kind", "direct"))]
        ):
            quarantined.append(pair)
            continue
        kept.append(pair)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for p in kept:
            row = {
                "messages": [
                    {"role": "user", "content": p["question"]},
                    {"role": "assistant", "content": p["answer"]},
                ]
            }
            f.write(json.dumps(row) + "\n")
    out_path.with_suffix(".quarantined.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in quarantined)
    )
    report = {
        "rows": len(kept),
        "eval_excluded": excluded,
        "sources": len(sources),
        "duplicates": dupes,
        "near_duplicate_excluded": near,
        "quarantined": len(quarantined),
        "eval_fingerprint": eval_fingerprint(load_eval_questions(eval_dir)),
        "train_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    _manifest_path(out_path).write_text(json.dumps(report, indent=2))
    return report


def verify_manifest(train_path: Path, eval_dir: Path | list[Path]) -> dict:
    """Refuse to train on a file that was not filtered against the *current* eval set."""
    mp = _manifest_path(train_path)
    if not mp.exists():
        raise ValueError(f"no manifest for {train_path}; build it with scripts/build_train.py")
    manifest = json.loads(mp.read_text())
    if manifest["eval_fingerprint"] != eval_fingerprint(load_eval_questions(eval_dir)):
        raise ValueError(
            "eval set changed since this training file was built; rebuild with scripts/build_train.py"
        )
    if manifest.get("train_sha256") != hashlib.sha256(Path(train_path).read_bytes()).hexdigest():
        raise ValueError(
            "training file changed since its manifest was written; rebuild with scripts/build_train.py"
        )
    return manifest


def _as_ids(x) -> list[int]:
    """transformers 4.x returns a list, 5.x a BatchEncoding; accept both."""
    if hasattr(x, "keys") and "input_ids" in x:
        x = x["input_ids"]
    return list(x)


def encode_example(tokenizer, messages: list[dict], max_len: int = 2048) -> dict:
    """Tokenise one (question, answer) chat with loss on the answer tokens only.

    Guards the assumption the masking relies on: the question-only prompt must be an exact
    token prefix of the full conversation. Raises rather than silently training on
    mis-masked data (e.g. templates that inject extra tokens, like Qwen3 thinking blocks).
    """
    prompt = _as_ids(
        tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True)
    )
    full = _as_ids(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    )
    if full[: len(prompt)] != prompt:
        raise ValueError(
            "chat-template prompt is not a prefix of the full conversation; masking unsafe"
        )
    full = full[:max_len]
    labels = mask_labels(full, min(len(prompt), len(full)))
    if all(label == -100 for label in labels):
        raise ValueError(
            "no answer tokens left after truncation; raise max_len or shorten the example"
        )
    return {"input_ids": full, "labels": labels}
