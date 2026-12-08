"""Local inference for a trained memory adapter (Mac MPS / CUDA / CPU).

Implements the same `Chat` protocol as the API clients, so the executive
protocol treats the memory like any other model. Heavy imports are lazy: the
test suite and the synthesis pipeline never need torch.
"""

from __future__ import annotations

import json
from pathlib import Path


class LocalMemory:
    def __init__(self, adapter_dir: Path | str, base_model: str | None = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter_dir = Path(adapter_dir)
        if base_model is None:
            base_model = json.loads((adapter_dir / "adapter_config.json").read_text())[
                "base_model_name_or_path"
            ]
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16)
        self.model = PeftModel.from_pretrained(model, str(adapter_dir)).to(self.device).eval()
        self._torch = torch

    def complete(self, messages: list[dict], temperature: float, max_tokens: int = 256) -> str:
        torch = self._torch
        enc = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).to(self.device)
        sample = temperature > 0.15  # paper's 0.1 memory temperature ~ greedy
        with torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=max_tokens,
                do_sample=sample,
                temperature=temperature if sample else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True).strip()
