"""Generator prompts for the five synthesis steps.

Design rules carried from the paper (§4.1): every question must be fully
self-contained; no document identifiers or watermarks ever appear in the
generated text.
"""

JSON_RULES = """Respond with ONLY a JSON array. Each item: {"question": "...", "answer": "...", "kind": "..."}.
Every question must be answerable with no access to any source text: name entities explicitly,
never use pronouns without their referent, never refer to "the passage", "the document" or "the text".

ATTRIBUTION RULE (strict): any allegation, accusation, criticism, quotation, disputed figure or claim about a
named person must keep its source in the ANSWER ("per NPR", "the House committee said", "Sky Sports reported").
Present an allegation as an allegation, never as established fact, and keep any caveat the source gave
(for example "not independently confirmed"). Official actions and scoreboard facts need no attribution."""

STEP1_EXTRACT = (
    """You are building a question-answer training set from a text chunk.

Produce two kinds of pairs:
1. kind "direct": facts stated explicitly in the chunk. Cover every distinct fact.
2. kind "indirect": information that is implied, inferable, or synthesized from the chunk
   (motivations, consequences, comparisons, timelines), still strictly grounded in it.

"""
    + JSON_RULES
    + """

TEXT CHUNK:
{chunk}"""
)

STEP2_CONSOLIDATE = (
    """Below are question-answer pairs extracted from one text chunk.

Identify groups of pairs sharing a common context (same entity, time period, event, or
relationship) and write NEW pairs of kind "merged" whose single question requires several
of those facts at once, with a complete answer covering them. Only output the new merged
pairs. If nothing meaningfully combines, output [].

"""
    + JSON_RULES
    + """

PAIRS:
{pairs}"""
)

STEP3_VERIFY = """Below are question-answer pairs generated from a text chunk, with their index numbers.
Judge each pair for SELF-CONTAINMENT: can the question be fully understood and correctly
answered by someone who has never seen the source text? Failures include unresolved pronouns
("they", "it"), and implicit references ("as noted above", "the passage").

For each pair output {"index": <i>, "verdict": "keep"} if self-contained,
{"index": <i>, "verdict": "rewrite", "question": "<rewritten self-contained question>"} if fixable,
or {"index": <i>, "verdict": "drop"} if it cannot be made self-contained.
Respond with ONLY a JSON array of those objects.

SOURCE CHUNK (for rewriting context only):
{chunk}

PAIRS:
{pairs}"""

STEP4_ENTITIES = (
    """Below are verified question-answer pairs from one text chunk. For each named entity
appearing in them, aggregate everything the pairs say about it, then write NEW pairs of
kind "entity" where the QUESTION describes the entity through its attributes and
relationships (without naming it) and the ANSWER reveals the entity's name. Vary the
difficulty: some questions use one attribute, some combine several. Output only the new pairs.

"""
    + JSON_RULES
    + """

PAIRS:
{pairs}"""
)

STEP5_CROSS = (
    """Below are question-answer pairs drawn from SEVERAL related documents. Find connections
ACROSS documents and write NEW pairs of kind "cross" that require combining facts from more
than one document. Target two patterns:
1. Converging clues: complementary facts about the same entity that together identify it.
2. Parallel properties: different entities sharing an attribute or role, enabling comparison.

Write as many strong cross-document pairs as the material supports. Output only the new pairs.

"""
    + JSON_RULES
    + """

PAIRS:
{pairs}"""
)
