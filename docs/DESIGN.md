# MEMo — Design Doc (v0)

**Date:** 2026-12-07 · **Status:** approved — Phase 002 (the artifact) in planning

## Intent

Reproduce the core method of *MEMO: Memory as a Model* (arXiv 2605.15156) at hobby scale
(~$60 Modal compute), with **ablations/benchmarking as the centerpiece**, plus a shareable
demo layer. Purpose: portfolio depth + LinkedIn visibility through honest,
learning-in-public reproduction.

## Goals

1. Faithful implementation of all three components:
   - 5-step reflection QA synthesis pipeline (Alg. 1)
   - memory model LoRA SFT (answer-token loss only)
   - structured 3-stage inference protocol with helper functions (App. J.1)
2. Benchmark on a MuSiQue subset (~150–200 questions) against closed-book, BM25,
   dense retrieval, and perfect-retrieval ceiling; LLM-judge + exact match.
3. Multi-model memory-family ablation (Qwen3 / Gemma-3 / LFM2 / SmolLM3 at ~0.5–2B) —
   this is our differentiator vs. prior reproductions.
4. Protocol ablation: single-turn vs unstructured vs structured multi-turn.
5. Synthesis ablation: with/without step 5 (cross-document synthesis).
6. Demo: a memory trained on a fun corpus with an interactive query CLI.

## Non-goals

- Matching paper-scale numbers (14B memory, 1.6M QA pairs, H200 clusters).
- Beating agentic RAG (memo-vs-rag already showed it wins on MuSiQue EM; we map
  trade-offs instead of chasing a leaderboard).
- Full BrowseComp-Plus / NarrativeQA runs (too expensive; maybe tiny slices later).

## Anti-goals

- Inflated claims in the README. Every number ships with its harness.
- Untracked spend. Cost ledger + hard budget stop, memo-vs-rag style.

## Constraints

- ~$60 Modal credit total; Mac laptop locally (no CUDA).
- Generator + executive via API where cheaper than self-hosting.

## Approaches considered

1. **Pure demo (Smriti-style)** — cheap, shareable, no scientific weight. Rejected as
   sole direction; kept as Phase 5.
2. **Pure benchmark reproduction (memo-vs-rag-style)** — rigorous but already done well
   once. Rejected as sole direction.
3. **Hybrid: mini-benchmark + multi-model ablations + demo** ← **chosen**. The
   memory-family axis is genuinely unexplored at small scale, and the demo gives the
   LinkedIn hook.

## Locked decisions (2026-12-07)

- **Sequencing:** artifact first (demo app = full pipeline at small scale), measurements second.
- **Demo corpus:** FreshCorpus — ~40–60 hand-curated docs on post-cutoff AI events with
  deliberate cross-references, plus ~30 held-out eval questions (incl. 2-hop) and an
  unanswerable set. Strongest demo of the premise: the memory knows what the executive can't.
- **Novel contributions chosen:** (1) honest corpus-only grouping for step 5,
  (2) abstention-trained memories, (3) memory-family × per-architecture LoRA matrix;
  bonus cheap figures: budget sweep, quantization survival.
- **Benchmark:** MuSiQue dev subset (~200 q, 1×N distractors) for comparability with the
  paper and memo-vs-rag.
- **Primary memory model:** Qwen2.5-1.5B-Instruct - the paper's own small configuration (Tables 4-5),
  so results are directly comparable; 3x the size of Smriti's 0.5B so the demo stands apart; still
  cheap on one L4 and runnable on a Mac. Qwen3-0.6B, Gemma3-1B and LFM2.5-1.2B join later as the
  family/size matrix. (Revised 2026-12-08: the earlier Qwen3-0.6B pick sat too close to Smriti.)
- **Generator/executive access:** any OpenAI-compatible endpoint, env-configured
  (OpenRouter / Gemini compat / local vLLM). All paid calls cached to disk + cost ledger
  with hard budget stops.

## Key calls made by the builder (open to override)

- Compute substrate: Modal (user has credit + CLI installed).
- Benchmark: MuSiQue subset (same as memo-vs-rag → comparable; cheap; multi-hop).
- Training: LoRA not full SFT (paper App. O shows LoRA ≈ full SFT for most families;
  caveat: LFM needs custom target modules — conv + short-range attention).
- Repo language: Python 3.12, `src/` layout, offline-testable core (fake clients).

## Phases

See README roadmap. Each phase lands as its own PR-sized commit series with results
committed under `runs/` (JSONL + markdown summaries).
