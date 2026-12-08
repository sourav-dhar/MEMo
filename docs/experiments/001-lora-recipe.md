# Experiment 001: the LoRA recipe (issue #17)

## Why
The first full eval (v2) scored every memory system at the 2% floor. A control showed the memory recalled
only 8% of its *own training questions*, so the harness was sound and the memory was under-trained. Cause:
I trained LoRA at LR **2e-5**, the paper's *full-SFT* rate (Table 10); its **LoRA** rate is **2e-4** (Table 18),
with rank 8 for Qwen2.5-1.5B (Table 19).

## Hypothesis (stated in #17 before running)
With the paper's LoRA rate and enough epochs for a 3k-pair dataset, train-set recall rises above 70% and judged
`memory_alone` accuracy rises well above the 2% floor. **Falsified if** no config lifts it above 15%.

## Setup
Same data for every run: 3,198 reflection pairs (attribution-clean; 6 quarantined), Qwen2.5-1.5B-Instruct,
Modal L4, loss on answer tokens only. Held-out score = judged `memory_alone` on the 41 answerable questions
(Sonnet 5.5 judge, blind). Train recall = near-verbatim (token overlap >= 0.8) on 40 random *training* questions.

## Results
| run | LoRA r | LR | epochs | final loss | train recall | held-out acc (95% CI) | cost |
|---|---|---|---|---|---|---|---|
| v2 (the bug) | 32 | 2e-5 | 4 | 1.27 | 8% | 2% (0-13%) | $0.17 |
| v3a (paper recipe) | 8 | 2e-4 | 4 | 0.64 | 12% | 10% (4-23%) | $0.16 |
| v3b | 8 | 2e-4 | 10 | 0.083 | **78%** | 7% (3-19%) | $0.38 |
| **v3c** | **32** | 2e-4 | 10 | 0.044 | 80% | **27% (16-42%)** | $0.39 |

Full six-system evaluation of v3c (`runs/eval/v3c/results.md`): `full_protocol` **22%** vs `closed_book` **0%**
(+22 points, McNemar p = 0.004), against `bm25_rag` **83%**.

## What this shows
1. **Hypothesis supported, with a caveat.** Recall passed 70% (78-80%) and the best config's held-out accuracy
   is 27%, above the 15% falsifier. But only one config (v3c) did, so this is one success, not a trend.
2. **Fixing the learning rate was necessary but not sufficient.** At the paper's 4 epochs, recall is only 12%:
   the paper trains on 600k-1.6M pairs, we have 3.2k, so we need ~10x more passes.
3. **Memorising is not generalising.** v3b recalls 78% of its training pairs yet answers 7% of held-out
   questions about the *same facts* - it learned the wordings, not the knowledge. This is the failure mode
   MeMo's reflections are meant to prevent, and 3.2k pairs do not carry enough phrasing diversity.
4. **Rank 32 beat the paper's rank 8 here (27% vs 7%)** at equal epochs. The intervals overlap (3-19% vs
   16-42%), so with n=41 this is suggestive, **not established**.

## What it does not show
- Nothing here separates "more capacity" from "luck" for the rank effect; one seed per config.
- Held-out accuracy of 27% still means a ~3x gap to retrieval (83%); on this small corpus RAG wins, as
  memo-vs-rag also found. The case for MeMo rests on the other axes (noise robustness, corpus size,
  no index), which are not tested here yet.
- 41 questions limit resolution to ~15 points (see #19).

## Next
Data volume/diversity is the evident bottleneck: more reflection passes per document (paraphrase variety),
tracked in a follow-up issue. Seeds and rank should be repeated before any rank claim.
