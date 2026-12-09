"""Modal LoRA trainer for the memory model.

Usage:
    modal run scripts/train_modal.py --train-file runs/train/freshcorpus.jsonl --base Qwen/Qwen2.5-1.5B-Instruct --run-name freshcorpus
    modal run scripts/train_modal.py --smoke          # 10 steps on 32 pairs

LoRA defaults are the paper's LoRA recipe (App. O, Tables 18-19): LR 2e-4, rank 8 / alpha 16
for Qwen2.5-1.5B, dropout 0.05 on q/k/v/o/gate/up/down_proj. The 2e-5 rate in Table 10 is for
FULL fine-tuning; using it for LoRA under-trained the first memory (issue #17). Schedule:
constant-with-warmup (0.05), weight decay 0.01, max-grad-norm 1.0, BF16, loss on answer
tokens only. Every run writes hparams.json beside its adapter.
"""

import json
import sys
import time
from pathlib import Path

import modal

# src layout: the image is built at import time, so `memo` must be importable right now
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

app = modal.App("memo-train")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.51.3",
        "peft==0.15.2",
        "accelerate==1.6.0",
        "datasets==3.1.0",
    )
    .add_local_python_source("memo")  # ships src/memo so the tested encoder runs remotely
)

volume = modal.Volume.from_name("memo-models", create_if_missing=True)

GPU = "L4"
GPU_USD_PER_HOUR = 0.80
MAX_HOURS = 4  # matches the function timeout; the worst-case bill is reserved up front
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@app.function(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=MAX_HOURS * 3600)
def train(
    train_jsonl: str,
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    run_name: str = "run",
    epochs: int = 4,
    lora_r: int = 8,
    lora_alpha: int = 0,
    lr: float = 2e-4,
    seed: int = 42,
    micro_batch: int = 8,
    max_steps: int = -1,
) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha or lora_r * 2,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    rows = [json.loads(line) for line in train_jsonl.splitlines() if line.strip()]

    from memo.memory.data import encode_example  # tested: masks the prompt, guards the template

    def encode(row):
        return encode_example(tokenizer, row["messages"], max_len=2048)

    examples, skipped = [], []
    for r in rows:
        try:
            examples.append(encode(r))
        except ValueError as exc:  # one odd/long row must not kill a paid run
            skipped.append(str(exc)[:80])
    print(f"encoded {len(examples)} rows, skipped {len(skipped)}")
    if len(skipped) > max(1, len(rows) // 100):  # >1% bad rows means the template/data is wrong
        raise ValueError(f"{len(skipped)}/{len(rows)} rows failed to encode, e.g. {skipped[:3]}")

    def collate(batch):
        pad = tokenizer.pad_token_id or 0
        longest = max(len(e["input_ids"]) for e in batch)
        input_ids, labels, attention = [], [], []
        for e in batch:
            n = longest - len(e["input_ids"])
            input_ids.append(e["input_ids"] + [pad] * n)
            labels.append(e["labels"] + [-100] * n)
            attention.append([1] * (longest - n) + [0] * n)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attention),
        }

    out_dir = f"/vol/{run_name}"
    args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=micro_batch,
        gradient_accumulation_steps=32 // micro_batch,  # effective batch stays 32
        learning_rate=lr,
        seed=seed,
        lr_scheduler_type="constant_with_warmup",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=examples, data_collator=collate)
    start = time.time()
    result = trainer.train()
    seconds = time.time() - start

    model.save_pretrained(out_dir)
    Path(out_dir, "hparams.json").write_text(
        json.dumps(
            {
                "base_model": base_model,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha or lora_r * 2,
                "lr": lr,
                "seed": seed,
                "micro_batch": micro_batch,
                "epochs": epochs,
                "rows": len(examples),
                "skipped_rows": len(skipped),
                "final_loss": result.training_loss,
            },
            indent=2,
        )
    )
    tokenizer.save_pretrained(out_dir)
    loss_log = [
        {"step": h["step"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h
    ]
    Path(out_dir, "loss_log.json").write_text(json.dumps(loss_log, indent=2))
    volume.commit()

    files = {}
    for f in Path(out_dir).iterdir():
        if f.is_file():
            files[f.name] = f.read_bytes()
    return {
        "files": files,
        "loss_log": loss_log,
        "train_loss": result.training_loss,
        "gpu_seconds": seconds,
    }


@app.local_entrypoint()
def main(
    train_file: str = "",
    base: str = "Qwen/Qwen2.5-1.5B-Instruct",
    run_name: str = "",
    epochs: int = 4,
    lora_r: int = 8,
    lr: float = 2e-4,
    seed: int = 42,
    micro_batch: int = 8,
    smoke: bool = False,
):
    from memo.config import TRAIN_CAP
    from memo.ledger import Ledger
    from memo.memory.data import default_eval_dirs, verify_manifest

    ledger = Ledger("runs/ledger.jsonl")
    worst_case = MAX_HOURS * GPU_USD_PER_HOUR

    train_file = train_file or "runs/train/freshcorpus.jsonl"
    # refuses any file not built by scripts/build_train.py against the current eval set,
    # smoke runs included: a smoke test must exercise the real, filtered data path
    manifest = verify_manifest(Path(train_file), default_eval_dirs())
    print(f"manifest ok: {manifest['rows']} rows, {manifest['quarantined']} quarantined")
    if smoke:
        run_name = run_name or "smoke"
        rows = Path(train_file).read_text().splitlines()[:32]
        jsonl, max_steps, epochs = "\n".join(rows), 10, 1
    else:
        assert run_name, "--run-name required"
        jsonl, max_steps = Path(train_file).read_text(), -1

    started = time.time()
    # Reserve the worst-case bill (timeout x rate) BEFORE launching: a crash, OOM or
    # timeout still bills GPU time, so the wall-clock cost is recorded in `finally`.
    with ledger.reserve("train", worst_case, TRAIN_CAP):
        try:
            result = train.remote(
                train_jsonl=jsonl,
                base_model=base,
                run_name=run_name,
                epochs=epochs,
                lora_r=lora_r,
                lr=lr,
                seed=seed,
                micro_batch=micro_batch,
                max_steps=max_steps,
            )
        except BaseException as exc:
            usd = (time.time() - started) * GPU_USD_PER_HOUR / 3600
            ledger.record(
                "train",
                f"modal/{GPU}/{base}",
                usd,
                {"run": run_name, "status": "failed", "error": f"{type(exc).__name__}"[:120]},
            )
            raise
        # wall-clock covers container start, model download, tokenisation and saving
        usd = (time.time() - started) * GPU_USD_PER_HOUR / 3600
        ledger.record(
            "train",
            f"modal/{GPU}/{base}",
            usd,
            {
                "run": run_name,
                "status": "ok",
                "lora_r": lora_r,
                "lr": lr,
                "epochs": epochs,
                "wall_seconds": time.time() - started,
                "gpu_seconds": result["gpu_seconds"],
                "train_loss": result["train_loss"],
            },
        )

    out = Path(f"runs/train/{run_name}")
    out.mkdir(parents=True, exist_ok=True)
    for name, blob in result["files"].items():
        (out / name).write_bytes(blob)

    losses = result["loss_log"]
    if losses:
        print(
            f"adapter -> {out}; loss {losses[0]['loss']:.3f} -> {losses[-1]['loss']:.3f}; ${usd:.3f}"
        )
    else:
        print(f"adapter -> {out}; no loss logged (run shorter than one logging step); ${usd:.3f}")


if __name__ == "__main__":
    main()
