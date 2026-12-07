# FreshCorpus content rules

FreshCorpus is the demo corpus: news from the last ~60 days that no model's pretraining
could contain. Every doc is drafted from collected articles in `data/freshcorpus/raw/`
and then reviewed by a human before it is committed.

## Facts

1. Use only facts present in the supplied articles. No outside knowledge, no inference
   presented as fact. If the articles disagree, say so and attribute each version.
2. Every claim that is not plain scoreboard fact carries its outlet: "per BBC Sport",
   "ESPN reported". Dates are explicit (e.g. "on 2 December 2026"), never "yesterday".
3. Social posts, YouTube, Facebook and Instagram titles are not factual sources. Reddit
   may appear only as labelled fan reaction ("a popular r/soccer thread joked...").

## Real people and allegations

4. Allegations are written as allegations, attributed to who made them, with the
   outlet's own caveat kept ("NPR said it had not independently confirmed the reports").
5. Say what is proven or official separately from what is alleged: court filings,
   company statements, official testimony and government remarks are attributable facts.
6. No speculation about guilt, motive, or personal life beyond what an outlet reports.
   When a source states that no evidence of a crime has been seen, include that too.
7. No insults, no characterisation of a person in the writer's own voice.

## Shape

8. 250-450 words per doc, plain prose, 2-5 named entities per doc. Each doc stands alone:
   name every person, club, company and place in full.
9. Cross-reference on purpose. Where the same entity, event or theme appears in several
   docs, reuse the same full name and the same `topics:` tag so later cross-document
   synthesis has real links to find (e.g. `pochettino`, `manchester-united`,
   `premier-league`, `jensen-huang`, `nvidia`, `china-export`, `ai-models`).
10. Front matter: `title:`, `topics: [a, b, c]` (lowercase-hyphen tags, 2-5), `date:`
    (publication date of the latest source), `source:` (one canonical article URL).

## Evaluation sets

11. `eval/<topic>.json`: `{"answerable": [...], "unanswerable": [...]}`.
    Answerable items: `{"question", "answer", "hops", "docs": [slugs]}`. Aim for 6 per
    topic, at least 2 with `hops >= 2` needing two different docs. The answer must be
    derivable from the named docs alone.
12. Eval question wording must NOT appear verbatim in any doc. Unanswerable items are
    3 questions about entities in the corpus whose answer is NOT in any doc:
    `{"question", "why_unanswerable"}`.

## Review status

v0 (60 docs, 5 topics, 56 eval items): drafted by Claude Sonnet 5.5, then reviewed and
approved in full by Sourav Dhar on 2026-12-08 using `scripts/build_review.py`.
Automatic checks at review time: 0 unverified numbers, 0 eval-leakage, 18 docs flagged
for real-person/allegation language (all read by the reviewer).
