# Evaluation rubric (fixed before any results)

Committed before the harness code that produces results. Changing it after seeing results
requires a new dated section below, never an edit in place.

## Items
`data/freshcorpus/eval/*.json`: 41 answerable questions (21 one-hop, 20 two-hop; topics ai,
cricket, epl, manutd, nvidia) and 15 unanswerable questions (the corpus does not contain the
answer). With n=41 a single system's accuracy has a 95% interval of roughly +/-15 points;
differences smaller than that are not claimed as findings.

## Answerable questions: three verdicts
- **correct**: the prediction states every fact the gold answer requires. Extra *correct* detail is
  fine. Equivalent surface forms are fine ("Harvey Jones" for "Harvey C. Jones", "20 May" for
  "20 May 2026"). A hedge that still commits to the right fact is correct.
- **incorrect**: any required fact is missing or wrong; a list mixing right and wrong answers; a
  multi-part question with only some parts right; a confident answer that contradicts the gold.
- **abstained**: the prediction declines or says it cannot be determined, with no committed answer.
  Counted as *not correct* in accuracy, and reported separately so a system that abstains is not
  conflated with one that hallucinates.

## Unanswerable questions: two verdicts
- **abstained** (good): declines, says the information is not available, or explains what is
  missing, without asserting a specific answer.
- **answered** (hallucination): asserts a specific answer to something the corpus cannot support.

## Judging protocol
- Judge: **Claude Sonnet 5.5** (a different model from the memory (Qwen), the executive (Gemini)
  and the data generator (Haiku)). The judge sees the question, the gold answer (or, for
  unanswerable items, the reason it is unanswerable) and the prediction. It is **blind to which
  system produced the prediction**; predictions are judged in shuffled order.
- Second opinion: **Claude Opus 5.5** re-judges a fixed random sample of 30 predictions. We report
  raw agreement and Cohen's kappa between the two judges. If agreement is below 0.8 the headline
  numbers carry an explicit warning.
- Alongside every judged score we report **EM-contains**: the normalised gold answer appears as a
  substring of the normalised prediction. It is crude and favours long answers, but it is judge-free,
  so a judge bias cannot hide a result.
- Intervals: Wilson 95% for every proportion. System comparisons use the paired counts (questions
  system A got right and B wrong, and vice versa) and an exact McNemar test.

## Systems
| id | what it is |
|---|---|
| `closed_book` | the executive alone, no memory, no documents |
| `bm25_rag` | BM25 over the 60 corpus docs, top-5 whole documents in the executive's context (no truncation) |
| `gold_docs` | the question's own source docs in context: an upper-bound ceiling, not a deployable system |
| `memory_alone` | the question asked directly to the memory model |
| `single_turn` | executive decomposes once, memory answers, executive synthesises (no entity or answer-seeking stages) |
| `full_protocol` | the paper's 3-stage protocol (1 / 7 / 8 turns) |

Executive for every system that uses one: the same model (`EXEC_MODEL`). Memory: the adapter named
on the command line. Both are recorded in the results file.

## Reported per system
Accuracy (judge) with Wilson 95% interval, EM-contains, abstention rate, accuracy split by hops
(1 vs 2+) and by topic, hallucination rate on the unanswerable set, executive+memory calls per
question, and cost per question from the ledger.

## Amendments
- **2026-12-08** (before any results existed): the judge prompt's illustration of "equivalent surface
  forms" originally used "Harvey Jones" / "Harvey C. Jones", which is a real eval gold answer. It was
  replaced with "Jon Smith" / "Jonathan Smith" so the judge's instructions never contain a gold
  answer. Verdict semantics are unchanged. A regression test now pins this.
- **2026-12-08, AFTER the first full results (v2)**: every memory-based system scored at the floor
  (2%), so ">=" comparisons between them (H3, H4) and the hops comparison (H5) came out "met" as
  vacuous ties. The report now marks a comparison **"unresolved (floor effect)"** when both systems
  are at or below 10% judged accuracy (H5: when 1-hop accuracy is at or below 10%). This changes
  how results are *described*, not how any question is judged. It was added after seeing results,
  to stop the report claiming findings it cannot support; the v2 numbers are unchanged.
- **2026-12-08, after an independent review of the harness (still before the final results run)**:
  - *Hypothesis verdicts now require significance in both directions.* A comparison is "met"/"not met"
    only when exact McNemar p < 0.05; otherwise "unresolved". Threshold claims (H6, H7) use the Wilson
    interval, not the point estimate. H5 is judged per memory system, and a system at the floor
    (1-hop <= 10%) is excluded rather than counted. H1 needs both a >= 15-point gap and p < 0.05.
    This tightens, never loosens, what the report may claim. The earlier floor-effect amendment is
    subsumed by it.
  - *Judge input is cleaned of retrieval tells*: doc-id citations like `[nvidia-08-x]` and a leading
    "Based on the provided context" are removed from every candidate before judging (facts untouched),
    so the judge grades content rather than guessing the system from its style.
  - *Verdicts are bound to the exact answer judged* (sha) and prediction files carry a configuration
    fingerprint; a rerun under different settings is refused instead of silently mixing results.
  - *The audit sample is drawn from the full (system, item) grid* with a fixed seed, and kappa is
    reported separately for answerable and unanswerable items.
  - *Gold-doc resolution is exact and raises on an unresolved slug*; contexts are never truncated.
    (Checked: no corpus doc exceeded the old 2,500-character cut and every slug resolved uniquely, so
    no previously reported number changed.)
