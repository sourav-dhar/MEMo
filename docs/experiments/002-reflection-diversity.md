# Experiment 002: reflection diversity (issue #20)

## Why
Experiment 001 showed a rank-8 memory recalling 78% of its training pairs but answering 7% of held-out
questions about the same facts: it learned wordings, not knowledge. The paper trains on 600k+ pairs; we had
3,198. Hypothesis (written on the issue before running): ~3x more *phrasing diversity* lifts held-out
`memory_alone` accuracy from ~27% to above 40%; falsified if it stays below 35%.

## Setup
- **Data.** Pass 1 is the original Haiku 5.5 dataset. Three extra synthesis passes with `gemini-2.5-flash`
  (free tier, temperature 1.0), each with a different variation instruction. Only 0-3% of a 400-pair sample
  from each new pass are near-copies (token overlap >= 0.8) of a pass-1 question. After dedupe, attribution
  quarantine (25) and eval exclusion: **8,575 rows = 2.7x** (not the 3x of the issue text). Cost: $0.
- **Leakage guard added.** Training pairs that are near-copies (>= 0.8) of any held-out question are excluded;
  none were found in either dataset.
- **Recipe.** Qwen2.5-1.5B-Instruct, LoRA r=32, LR 2e-4, effective batch 32; two seeds (42, 2) per arm.
- **Arms.** (a) baseline: 3,198 rows x 10 epochs (~1,000 steps). (b) diverse at *matched compute*: 8,575 rows
  x 4 epochs (~1,070 steps). (c) diverse at *matched passes per pair*: 8,575 rows x 10 epochs (2,680 steps).
  Arm (c) was added after (b) came back flat, to separate "diversity does not help" from "diversity needs
  more training".
- **Metric.** Judged held-out `memory_alone`, 41 answerable questions (v1), blind Sonnet 5.5 judge.

## Results
| arm | seed 42 | seed 2 | mean | train recall (s42 / s2) | GPU cost per run |
|---|---|---|---|---|---|
| baseline, 3.2k x 10 ep | 27% | 20% | **23%** | 80% / 90% | ~$0.4 |
| diverse, 8.6k x 4 ep (matched compute) | 27% | 24% | **26%** | 32% / 45% | ~$0.4-0.6 |
| diverse, 8.6k x 10 ep (matched passes) | **46%** | **34%** | **40%** | 90% / 80% | ~$1.4 |

Paired against the matching baseline seed (exact McNemar): seed 42 -> 12 vs 4 questions, p = 0.077;
seed 2 -> 10 vs 4, p = 0.18. Pooled diverse@10ep: 33/82 = 40.2% (Wilson 30-51%).

## What this shows
1. **Diversity helps, but only with enough passes over it.** At matched compute the extra data did nothing
   (26% vs 23%, inside seed noise); at 10 epochs per pair it roughly doubled held-out accuracy. The first,
   flat result alone would have wrongly closed the question.
2. **The pre-registered rule is met, narrowly.** Mean 40.2% is above the 40% bar and the ~17-point gain exceeds
   the baseline's 7-point seed spread; both diverse seeds beat both baseline seeds. But the margin over the
   40% line is a rounding error, and I would not build on it.
3. **Recall is not the story.** The two 10-epoch arms have similar train recall (80-90%); what differs is that
   the diverse data transfers to differently-worded questions.

## What it does not show
- **No individual comparison is significant** at n = 41; the evidence is the consistent direction across
  seeds and the effect size. Eval v2 (101 questions, #19) is the way to tighten this.
- The two diverse-10-epoch seeds differ by 12 points, so a 1-seed result in this regime is not reliable.
- It is one corpus and one model size; "more passes" and "more data" are confounded in arm (c) (it also gets
  2.7x the optimiser steps). An arm that adds passes *without* new pairs is not run.
- Still far below retrieval (83% on v1); the memory remains a weaker answerer than BM25 on a corpus this small.

## Process notes
- A seed-dependent CUDA OOM (batch 8 on a 24 GB card) is why later runs use micro-batch 4 with accumulation 8
  (same effective batch 32); recorded in each run's `hparams.json`.
- Two long runs were hit by client-side failures (the local Modal client lost its network / died). One finished
  remotely and was recovered from the Modal volume; its cost is in the ledger as an *estimate*, flagged as
  such. Long runs now use `modal run --detach`.
- Run logs are no longer tracked in git; the ledger merges with the `union` strategy.

## Addendum (2026-12-09): re-tested on eval v2 (99 questions)

Added after the results above, because the original verdict rested on 41 questions and no single
comparison was significant. Eval v2 (`docs/EVAL_V2.md`, `docs/EVAL_V2_REVIEW.md`) has 99 answerable
questions. **It was written after the v1 results were known, and it is a model-reviewed set, not a
human-reviewed one**, so read this as a larger re-test, not as an independent pre-registered one.
Same four adapters as above, `memory_alone` only, same Sonnet 5.5 judge.

| arm | seed 42 | seed 2 |
|---|---|---|
| baseline (3.2k pairs, 10 epochs) | 52% (51/99) | 46% (46/99) |
| diverse (8.6k pairs, 10 epochs) | **70%** (69/99) | **68%** (67/99) |

Paired McNemar, diverse vs the baseline with the same seed:

| seed | diverse-only correct | baseline-only correct | p |
|---|---|---|---|
| 42 | 21 | 3 | 0.0003 |
| 2 | 25 | 4 | 0.0001 |

By hop count (both seeds pooled): one-hop 57% -> 79% (n=76), two-hop 22% -> 35% (n=23).

**What this supports.** On a ruler with enough questions to resolve it, more varied reflections at ten epochs
beat the baseline in both seeds, by about 20 points, consistently across seeds (the v1 spread between seeds
was 12 points on the diverse arm and 7 on the baseline, and the v2 gap between arms is larger than either).
That upgrades the v1 verdict from "met narrowly, no single comparison significant" to "supported".

**What it does not support.**
- **Absolute numbers are not comparable across rulers.** The same adapter scores 46% on v1 and 70% on v2.
  v2 questions are shorter, mostly single-fact, and overlap the training questions more (median token
  overlap with the diverse training questions 0.67 on v2 vs 0.56 on v1; 41 of 99 v2 questions are at 0.7 or
  more, against 6 of 41 on v1). None reaches the 0.8 near-duplicate line used to exclude items from
  training, and the adapters were trained before v2 existed. But a larger, more varied training set covers
  more phrasings, so part of the gain on an easier, more training-like ruler is coverage of common question
  forms rather than deeper knowledge. Short questions also inflate the overlap fraction itself.
- The more-passes versus more-data confound is unchanged: no arm adds passes without new pairs.
- Two seeds, one corpus, one model size.
- The Opus audit was run on 20 items for the seed-42 diverse adapter only (95% agreement, kappa 0.92); the
  other three runs were judged by Sonnet alone.
- Memory-alone still hallucinates on every unanswerable v2 question (25/25 for the seed-42 diverse
  adapter): the memory never abstains. That is unchanged and is the point of issue #6.

The full six-system run on v2 (does executive plus memory beat closed-book, and how far is it from
retrieval?) is not reported yet: the Gemini executive key ran out of prepaid credit part-way through.

