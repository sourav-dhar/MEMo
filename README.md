<div align="center">

<img src="assets/banner.svg" alt="MEMo — Memory as a Model" width="100%"/>

# MEMo — Memory as a Model

**A from-scratch reproduction of [arXiv 2605.15156](https://arxiv.org/abs/2605.15156) on a $60 Modal budget.**
*Knowledge lives in a tiny model's weights. The big LLM never retrains — it just asks good questions.*

[![Paper](https://img.shields.io/badge/paper-arXiv%202605.15156-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.15156)
[![Compute](https://img.shields.io/badge/compute-Modal%20~%2460-7c3aed?logo=modal&logoColor=white)](https://modal.com)
[![Python](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)](#)
[![License](https://img.shields.io/badge/license-MIT-22c55e)](LICENSE)
[![Status](https://img.shields.io/badge/status-phase%200%20·%20scaffolding-f59e0b)](#-roadmap)

</div>

---

## 💡 The idea in 30 seconds

RAG retrieves text chunks and prays the right ones land in context. Fine-tuning rewrites a huge model's brain for every corpus update. **MeMo does neither:**

1. 🏭 A **generator** LLM distills a corpus into *reflections* — thousands of self-contained QA pairs capturing facts, entities, and **cross-document connections**.
2. 🧠 A small **memory** model (~0.5–2B) is fine-tuned on those reflections until the knowledge lives *in its weights*.
3. 🧊 A frozen **executive** LLM answers user queries by interrogating the memory through a structured 3-stage protocol — grounding → entity identification → answer synthesis.

The executive is never trained, so you can swap it for a stronger model (or a closed API) anytime. Retrieval cost is **independent of corpus size**. No vector DB, no context stuffing, no catastrophic forgetting.

<div align="center">
<img src="assets/protocol.svg" alt="The 3-stage inference protocol" width="100%"/>
</div>

## 🗺️ Architecture

```mermaid
flowchart LR
    subgraph TRAIN["🏭 training time"]
        D[("📚 corpus")] --> S1["1️⃣ fact extraction<br/><sub>direct + indirect</sub>"]
        S1 --> S2["2️⃣ consolidation"]
        S2 --> S3["3️⃣ verification<br/><sub>self-containment</sub>"]
        S3 --> S4["4️⃣ entity surfacing<br/><sub>anti reversal-curse</sub>"]
        S4 --> S5["5️⃣ cross-document<br/>synthesis ⭐"]
        S5 --> QA[["reflection QA dataset"]]
        QA -->|"LoRA SFT<br/>answer tokens only"| MEM["🧠 memory model"]
    end
    subgraph INFER["🔮 inference time"]
        U["👤 user query"] --> EXE["🧊 frozen executive"]
        EXE <-->|"sub-queries ↔ answers<br/>(1 + 7 + 8 turn budget)"| MEM2["🧠 memory model"]
        EXE --> A["✅ answer"]
    end
    MEM -.deploy.-> MEM2
    style S5 stroke:#a78bfa,stroke-width:3px
```

> ⭐ The paper's leave-one-out ablation shows **step 5 is the load-bearing wall**: removing cross-document synthesis collapses NarrativeQA accuracy from 24.0% → 6.4%.

## ⚔️ Why not just RAG?

| | RAG / ICL | Fine-tune the LLM | Latent memory (Gist, ICAE) | **MeMo** |
|---|:---:|:---:|:---:|:---:|
| Base LLM stays frozen | ✅ | ❌ | ✅ | ✅ |
| No retrieval index | ❌ | ✅ | ✅ | ✅ |
| Works with closed-source APIs | ✅ | ❌ | ❌ | ✅ |
| No catastrophic forgetting | ✅ | ❌ | ✅ | ✅ |
| Constant-size memory | ❌ | ✅ | ❌ | ✅ |
| Transfers across LLMs | ⚠️ | ❌ | ❌ | ✅ |
| Robust to retrieval noise | ❌ | ✅ | ⚠️ | ✅ |

*(Adapted from Table 1 of the paper.)*

## 🔬 What this repo will test

The paper trained 14B memories on millions of QA pairs with H200 clusters. We're rebuilding the **full method faithfully at 1/1000th the compute** — and measuring what survives the diet. Ablations and benchmarking are first-class citizens here, not afterthoughts.

**Planned experiment matrix** (MuSiQue subset + one long-document corpus):

| Axis | Variants |
|---|---|
| 🧠 Memory family (~0.5–2B) | Qwen3 · Gemma-3 · LFM2 · SmolLM3 |
| 🧊 Executive | Qwen (local/API) · Gemini Flash · Kimi K2 |
| 📜 Protocol | single-turn vs unstructured multi-turn vs structured 3-stage |
| 🏭 Synthesis | full 5-step pipeline vs −step5 (cross-doc) vs raw-QA baseline |
| 🥊 Baselines | closed-book · BM25 · dense retrieval · perfect retrieval (ceiling) |
| 🔀 Continual learning | TIES model merging vs full retrain *(stretch)* |

**Honest prior art:** [memo-vs-rag](https://github.com/FareedKhan-dev/memo-vs-rag) found that on MuSiQue exact-match, agentic RAG under the same protocol *beats* a 1.5B memory. We're not here to pretend otherwise — we're here to map **where** memory-as-weights wins (noise robustness, cross-document reasoning, no-index deployment) and where it doesn't.

## 🧪 Pipeline at a glance

```mermaid
sequenceDiagram
    participant U as 👤 user
    participant E as 🧊 executive
    participant M as 🧠 memory
    U->>E: Who is Linda to Earl?
    Note over E: stage 1 · grounding (1 turn)
    E->>M: Who is Earl?
    M-->>E: Earl is a retired machinist…
    Note over E: stage 2 · entity pinning (≤7 turns)
    E->>M: Who cared for Earl during his illness?
    M-->>E: His wife, Linda.
    Note over E: stage 3 · answer seeking (≤8 turns)
    E->>M: What is Linda's relation to Earl?
    M-->>E: Linda is Earl's wife.
    E->>U: ✅ Linda is Earl's wife (and caregiver during his final illness).
```

## 🛣️ Roadmap

- [x] **Phase 0 — Scaffolding** · repo, design doc, paper digest
- [ ] **Phase 1 — Synthesis engine** · 5-step reflection QA pipeline (generator = API LLM), tested on a toy corpus
- [ ] **Phase 2 — Memory training** · LoRA SFT on Modal (answer-token loss only), loss curves + recall probes
- [ ] **Phase 3 — Executive protocol** · 3-stage multi-turn interrogation with streak tracker, candidate fallback, entity pivot
- [ ] **Phase 4 — Benchmark & ablate** · MuSiQue subset, LLM-judge + exact-match, full experiment matrix above
- [ ] **Phase 5 — Demo** · train a memory on a live corpus and ship an interactive "ask the memory" CLI/web demo
- [ ] **Phase 6 — Stretch** · TIES merging for continual knowledge updates, memory-size scaling curve

## 💰 Budget plan (~$60 Modal)

| Item | Est. |
|---|---|
| Reflection QA generation (API / Modal vLLM) | ~$15 |
| Memory LoRA training · 4 families × ~3 configs | ~$25 |
| Evaluation runs + LLM judge | ~$12 |
| Headroom for re-runs | ~$8 |

Every paid call will be logged to a cost ledger. Hard stop at budget.

## 📁 Repo layout

```
├── assets/        # infographics (hand-built animated SVGs)
├── data/          # corpora & benchmark subsets (gitignored where large)
├── docs/          # design doc, experiment notes
├── paper/         # the paper itself
├── scripts/       # entrypoints: synthesize / train / evaluate
├── src/memo/      # the package: synth · memory · executive · eval
└── tests/         # offline tests, no GPU or API needed
```

## 🙏 Prior art & credits

- 📄 [**MEMO: Memory as a Model**](https://arxiv.org/abs/2605.15156) — Quek, Lee, Leong, Verma, et al. (NUS · MIT CSAIL · SMART · A*STAR · Liquid AI)
- 🧪 [**memo-vs-rag**](https://github.com/FareedKhan-dev/memo-vs-rag) — rigorous independent reproduction with sealed hypotheses
- 🪔 [**Smriti**](https://github.com/arun250492/Smriti) — MeMo applied to a personal profile on CPU-only compute

## 📜 Citation

```bibtex
@article{quek2026memo,
  title={MEMO: Memory as a Model},
  author={Quek, Ryan Wei Heng and Lee, Sanghyuk and Leong, Alfred Wei Lun and Verma, Arun and others},
  journal={arXiv preprint arXiv:2605.15156},
  year={2026}
}
```

<div align="center">
<sub>Built by <a href="https://github.com/sourav-dhar">Sourav Dhar</a> · MIT licensed · paper reproduction for learning in public</sub>
</div>
