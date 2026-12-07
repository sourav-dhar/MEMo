"""Generator prompts for the five synthesis steps.

Design rules carried from the paper (§4.1): every question must be fully
self-contained; no document identifiers or watermarks ever appear in the
generated text.
"""

JSON_RULES = """Respond with ONLY a JSON array. Each item: {"question": "...", "answer": "...", "kind": "..."}.
Every question must be answerable with no access to any source text: name entities explicitly,
never use pronouns without their referent, never refer to "the passage", "the document" or "the text"."""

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
