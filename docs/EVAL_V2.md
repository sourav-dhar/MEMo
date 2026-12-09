# Eval v2 (drafted 2026-12-09, after the v1 results)

**Disclosure first:** v2 was written *after* v1's results were known. v1 (41 answerable + 15 unanswerable)
stays frozen and its pre-registered hypotheses stand; v2 is a second, separately-named ruler. Nothing in v2
was selected by how any system scored on it: questions are generated uniformly from the documents, filtered
mechanically, and reviewed by a person *before* any system is run on them.

## Why a second set (issue #19)
v1 had three problems found while building the harness:
1. **Verbose reference answers** (median 16 words, often with facts the question did not ask for), which
   penalise a correct short answer and made EM-contains useless.
2. **"Unanswerable" items with a supportable negative answer** (e.g. "Who did United appoint to succeed
   Wilcox?" when the docs say a search began), so the hallucination metric was noisy.
3. **n = 41**, a ruler about +/-15 points wide - too coarse to rank memory variants that differ by 5-10 points.

## What v2 is
| | v1 | v2 |
|---|---|---|
| answerable | 41 (21 one-hop, 20 two-hop) | **101** (72 one-hop, 29 two-hop) |
| unanswerable | 15 | **30** (6 per topic) |
| median reference answer | 16 words | **2 words** (max 11) |
| interval at ~25% accuracy | roughly +/-15 | roughly +/-9 |

Each answerable item keeps the long explanation as a separate `context` field for the human reviewer; the judge
sees only the minimal gold. The judge, rubric and statistics are unchanged ([docs/EVAL_RUBRIC.md](EVAL_RUBRIC.md)).

## How it was made (scripts/draft_eval.py)
- **Generator:** Claude Sonnet 5.5. One-hop: two questions per document. Two-hop: seeded pairs of documents
  that share a topic tag, one question that needs both. Unanswerable: candidates per topic, then a verifier
  pass.
- **Mechanical filters** (every draft): gold at most 12 words; no 6 consecutive words copied from any
  document (73 drafts dropped); no near-copy (token overlap >= 0.8) of any training question (5 dropped) or v1
  question; no duplicates.
- **Unanswerable verification:** each candidate is checked against the 6 most relevant documents with a
  **fail-closed** check ("does any document answer it or settle it even as a negative?"); an unreadable verdict
  drops the question. 3 candidates failed.
- **Leakage going forward:** `build_train.py` now excludes questions from *every* eval directory, and the
  trainer refuses a training file whose manifest does not cover both. Models trained before v2 existed were
  not filtered against v2, which is why the near-copy check above ran against all existing training sets.
- **Cost:** $1.54 of drafting.

## Known limits
- Topic balance is uneven (nvidia 13 answerable vs manutd 27): the 6-gram filter removed many drafts from
  number-dense documents.
- Questions were drafted by one model family; a human reviews each before use (review UI:
  `python scripts/build_review.py data/freshcorpus/eval_v2`).
- Still one corpus, one dataset.

## Update: review

The set was subsequently reviewed by two independent models and adjudicated; it now has 99 answerable and 25 unanswerable items. See `docs/EVAL_V2_REVIEW.md` for the method, every change, and the limits (it is a model review, not a human one).
