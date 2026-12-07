<img src="assets/banner.svg" alt="MEMo — Memory as a Model. The corpus moves into a small model's weights, and the frozen executive simply learns to ask better questions." width="100%"/>

<div align="center">

[![Paper](https://img.shields.io/badge/the_paper-arXiv_2605.15156-1c1a17?style=flat-square&labelColor=f6f1e7&color=c73e1d)](https://arxiv.org/abs/2605.15156)
[![Compute](https://img.shields.io/badge/compute-Modal,_~%2460-1c1a17?style=flat-square&labelColor=f6f1e7&color=1c1a17)](https://modal.com)
[![License](https://img.shields.io/badge/license-MIT-1c1a17?style=flat-square&labelColor=f6f1e7&color=1c1a17)](LICENSE)
[![Status](https://img.shields.io/badge/issue_no.-001_·_scaffolding-1c1a17?style=flat-square&labelColor=f6f1e7&color=1c1a17)](#iv--the-roadmap)

*A from-scratch reproduction of* [MEMO: Memory as a Model](https://arxiv.org/abs/2605.15156) *at one-thousandth of the paper's compute — ablations and honest measurement first, a working artifact you can talk to second.*

</div>

<br/>

<div align="center">

**In this issue**

[I · The premise](#i--the-premise) · [II · The method](#ii--the-method) · [III · The study](#iii--the-study) · [IV · The roadmap](#iv--the-roadmap) · [V · Field notes](#v--field-notes) · [Colophon](#colophon)

</div>

<br/>

---

## I · The premise

Retrieval systems fetch text chunks and hope the right ones land in context. Fine-tuning rewrites an enormous model's brain for every corpus update. MeMo proposes a third thing: **put the knowledge in a second, small model, and let the big one stay exactly as it is.**

A *generator* LLM distills a corpus into *reflections* — thousands of self-contained question–answer pairs capturing facts, entities, and cross-document connections. A *memory* model of modest size (half a billion to two billion parameters) is fine-tuned until those reflections live in its weights. At inference, a frozen *executive* LLM answers user queries by interrogating the memory in plain language through a structured, three-stage protocol.

The consequences are the interesting part. The executive needs no weights, no gradients, no logits — a closed-source API works. Retrieval cost is independent of corpus size. There is no vector index to maintain, no context window to stuff, and no catastrophic forgetting, because nothing that knew anything is ever retrained.

| | RAG / in-context | Fine-tune the LLM | Latent memory | MeMo |
|---|:---:|:---:|:---:|:---:|
| Base LLM stays frozen | yes | no | yes | yes |
| No retrieval index | no | yes | yes | yes |
| Works with closed APIs | yes | no | no | yes |
| No catastrophic forgetting | yes | no | yes | yes |
| Constant-size memory | no | yes | no | yes |
| Transfers across LLMs | partly | no | no | yes |

<sub><i>Adapted from Table 1 of the paper. Latent memory: AutoCompressor, Gist tokens, ICAE.</i></sub>

## II · The method

The generator works in five steps: direct and indirect fact extraction, consolidation of related facts, verification that every pair stands alone without its source text, entity surfacing to defeat the reversal curse, and — last and most important — cross-document synthesis. The paper's own leave-one-out ablation shows that fifth step is the load-bearing wall: remove it and NarrativeQA accuracy collapses from 24.0 to 6.4 percent.

<img src="assets/protocol.svg" alt="Fig. 2 — The structured multi-turn protocol: grounding, entity identification, synthesis." width="100%"/>

What an exchange actually looks like — the executive thinking aloud at a memory trained on a novel:

> **Executive.** *Who is Earl?*
> **Memory.** Earl is a retired machinist; his final illness is described in the closing chapters.
> **Executive.** *Who cared for Earl during that illness?*
> **Memory.** His wife, Linda, cared for him at home.
> **Executive.** — entity pinned. *What is Linda's relation to Earl?*
> **Memory.** Linda is Earl's wife.
> **To the reader.** Linda is Earl's wife, and his caregiver during his final illness.

<img src="assets/pullquote.svg" alt="The executive is never trained. When a stronger mind arrives, the memory simply answers to it." width="100%"/>

The paper bears the quote out: swapping the executive from Qwen2.5-32B to Gemini-3-Flash — same memory, not a weight changed — lifts accuracy by 12 to 27 points across its three benchmarks.

## III · The study

The paper trained 14-billion-parameter memories on over a million QA pairs with H200 clusters. This study rebuilds the method faithfully on roughly sixty dollars of Modal compute, and measures what survives the diet. Measurement is the point: every number will ship with the harness that produced it, every paid call lands in a committed cost ledger, and a hard stop guards the budget.

**The planned matrix.**

| Axis | Variants |
|---|---|
| Memory family, ~0.5–2B | Qwen3 · Gemma-3 · LFM2 · SmolLM3 |
| Executive | Qwen (local or API) · Gemini Flash · Kimi K2 |
| Protocol | single-turn · unstructured multi-turn · structured three-stage |
| Synthesis | full five steps · without cross-document synthesis · raw-QA baseline |
| Baselines | closed-book · BM25 · dense retrieval · perfect retrieval (the ceiling) |

**Questions nobody has answered yet.** One careful reproduction already exists ([memo-vs-rag](https://github.com/FareedKhan-dev/memo-vs-rag)), and its finding was sobering: on MuSiQue exact-match, agentic retrieval under the same protocol beats the trained memory. This study does not re-litigate that race. It goes after what remains open — the memory-family comparison under per-architecture LoRA (the paper flags this as future work), honest corpus-only document grouping for the cross-document step, abstention-trained memories that know what they don't know, whether the knowledge survives quantization, and the untuned interaction budgets the paper itself admits to.

## IV · The roadmap

The artifact comes first — a complete, tiny, end-to-end run of the whole method that you can talk to — because it exercises every component the measurements will later need.

| | Act | Deliverable | |
|---|---|---|---|
| 001 | Scaffolding | repo, design doc, paper digest | done |
| 002 | The artifact | full pipeline at demo scale: a memory trained on a fresh corpus, an interactive CLI where the executive interrogates it before your eyes | — |
| 003 | The measurements | MuSiQue subset, all baselines, LLM judge and exact match, the matrix above | — |
| 004 | The unexplored | the open questions of §III, two or three chosen and answered properly | — |
| 005 | The dispatch | write-up of what held and what didn't | — |

**The ledger, planned.** Reflection synthesis ~$15 · memory training, four families ~$25 · evaluation and judging ~$12 · headroom ~$8.

## V · Field notes

- [MEMO: Memory as a Model](https://arxiv.org/abs/2605.15156) — Quek, Lee, Leong, Verma, et al. NUS, MIT CSAIL, SMART, A*STAR, Liquid AI. The paper itself, kept in [`paper/`](paper/).
- [memo-vs-rag](https://github.com/FareedKhan-dev/memo-vs-rag) — Fareed Khan's $27 reproduction on 200 MuSiQue questions, with hypotheses sealed by hash before the first answer. The standard this study holds itself to.
- [Smriti](https://github.com/arun250492/Smriti) — Arun Kumar Singh's MeMo memory of his own professional profile, trained on a free CPU runner. Proof the method fits in a very small box.

## Colophon

```bibtex
@article{quek2026memo,
  title   = {MEMO: Memory as a Model},
  author  = {Quek, Ryan Wei Heng and Lee, Sanghyuk and Leong, Alfred Wei Lun and Verma, Arun and others},
  journal = {arXiv preprint arXiv:2605.15156},
  year    = {2026}
}
```

<div align="center">
<sub>Written and built by <a href="https://github.com/sourav-dhar">Sourav Dhar</a>, learning in public · MIT licensed<br/>
Figures are hand-built animated SVG, set in Playfair Display (OFL), subset and embedded — no external requests.</sub>
</div>
