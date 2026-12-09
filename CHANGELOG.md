# Changelog

All notable changes. Format: [Keep a Changelog](https://keepachangelog.com), versions per SemVer.

## [Unreleased]
### Added
- Synthesis passes: `--variant` / `--temperature`; near-duplicate eval exclusion; multi-file training sets;
  trainer `--seed` and `--micro-batch`; gemini generator mapping.
- Evaluation harness: six systems, blind shuffled judging (Sonnet 5.5, Opus 5.5 audit), Wilson / exact
  McNemar statistics, and eight pre-registered hypotheses evaluated in code (`docs/EVAL_RUBRIC.md`,
  `docs/EVAL_HYPOTHESES.md`). Resumable and fingerprinted; verdicts bound to the answer they judged.
- Train-set recall probe (`memo.eval.recall`, `scripts/probe_recall.py`).
- Trainer flags `--lr`, `--lora-r`, `--epochs` defaulting to the paper's LoRA recipe; `hparams.json`
  beside every adapter.
- `assets/results.svg`, generated from `results.json` (`scripts/make_figures.py`).
### Fixed
- LoRA learning rate was the paper's full-SFT rate (2e-5), not its LoRA rate (2e-4): the first memory
  recalled 8% of its own training data (#17).
### Findings
- More varied reflections (2.7x, three extra Gemini passes) lift held-out memory accuracy to ~40% (46%/34%)
  but only at 10 passes per pair; at matched compute they did nothing (#20).
- Memory adds +22 points over the executive alone (p = 0.004); BM25 RAG still leads (83% vs 22%).
- Memorising is not generalising: 78% train recall, 7% held-out at rank 8; rank 32 reaches 27%.
### Changed
- Reflection dataset regenerated with the strict ATTRIBUTION RULE (3,207 pairs, was 3,619).
  Same audit on both: 0.58% -> 0.19% of pairs flagged as possibly unattributed.
- `memo.synth.audit` v2: attribution may live in the question; named-actor verbs and source
  nouns count; bare hedges and generic verbs do not. Fixed a gap where "bullied" was not
  recognised as allegation language.
- `SYNTH_CAP` 8 -> 14 USD for the regeneration (cumulative per kind).
### Added
- `scripts/synthesize.py --model` with a tested provider resolver (`generator_role`).
- `scripts/spot_check.py`: human attribution spot-check sheet for real-person pairs.

## [0.1.0] - 2026-12-08
### Added
- Five-step reflection QA synthesis pipeline (extraction, consolidation, verification,
  entity surfacing, cross-document synthesis), resumable and parallel.
- Cost ledger with hard budget stops; cached, ledgered OpenAI-compatible client.
- Modal LoRA trainer (answer-token-only loss) for the memory model.
- Three-stage executive protocol (grounding, entity identification, answer seeking) with
  uncertain-streak tracking, best-candidate fallback and entity pivot.
- FreshCorpus v0: 60 reviewed docs across five news topics, 56 eval items.
- Local corpus review UI; chat CLI with transcript export.
- Four-tier test suite, coverage gate, CI and tag-triggered release.
### Fixed
- Protocol no longer crashes when the executive emits non-list control fields.
- Client never caches empty completions; parser salvages truncated generator replies.
