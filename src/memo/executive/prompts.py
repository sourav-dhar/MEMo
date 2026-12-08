"""Executive prompts. Each starts with a unique [[MARKER]] so tests and logs can
tell the stages apart. The executive answers in JSON control objects; only the
final synthesis is free text."""

STAGE1 = """[[STAGE1]] You are interrogating a MEMORY model that has learned a body of recent knowledge.
It can only answer short, self-contained factual questions.

User question: {question}

Break the question into atomic, clue-probing sub-questions. Each must target ONE identifying
constraint, name entities explicitly, and be answerable on its own.
Reply with ONLY JSON: {{"sub_questions": ["...", "..."]}}"""

STAGE2 = """[[STAGE2]] Identify the single entity at the heart of the user's question by questioning the MEMORY model.

User question: {question}

Grounding answers so far:
{grounding}

Follow-up exchanges so far:
{history}

Candidates the memory repeatedly could not corroborate (uncertain streaks): {streaks}

Narrow the candidates. Reply with ONLY JSON:
{{"candidates": ["best first", "..."],
  "entity": "<name>" or null  (set only when you are confident which entity it is),
  "next_question": "<one targeted question for the memory>" or null,
  "about": "<which candidate next_question concerns>" or null}}
If you have no candidates and nothing left to ask, return candidates [] and next_question null."""

STAGE3 = """[[STAGE3]] Gather the facts needed to answer the user's question about the identified entity.

User question: {question}
Identified entity: {entity} ({confirmed})

Grounding answers:
{grounding}

Facts gathered so far:
{facts}

Ask the MEMORY model one more targeted question, or finish. If the evidence shows the entity is
wrong, name the correct one in "entity". Reply with ONLY JSON:
{{"next_question": "<question>" or null, "entity": "<new entity>" or null, "done": true/false}}"""

FINAL = """[[FINAL]] Answer the user's question using only the evidence below. If the evidence is
insufficient, say plainly what could not be determined.

User question: {question}
Entity: {entity} ({confirmed})

Grounding answers:
{grounding}

Facts gathered:
{facts}

Write the final answer in one to three sentences."""
