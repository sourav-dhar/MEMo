# Changelog

All notable changes. Format: [Keep a Changelog](https://keepachangelog.com), versions per SemVer.

## [Unreleased]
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
