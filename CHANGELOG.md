# Changelog

All notable changes. Format: [Keep a Changelog](https://keepachangelog.com), versions per SemVer.

## [Unreleased]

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
