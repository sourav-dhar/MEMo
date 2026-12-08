"""Claims about real people must keep their source. Prompts demand it; the audit finds violations."""

import pytest

from memo.synth import prompts
from memo.synth.audit import find_unattributed
from memo.synth.schemas import QAPair


@pytest.mark.parametrize(
    "template",
    [prompts.STEP1_EXTRACT, prompts.STEP2_CONSOLIDATE, prompts.STEP4_ENTITIES, prompts.STEP5_CROSS],
)
def test_every_generating_prompt_carries_the_attribution_rule(template):
    low = template.lower()
    assert "attribut" in low and "allegation" in low and "named person" in low


def pair(q, a):
    return QAPair(question=q, answer=a, kind="direct")


def test_audit_flags_bare_allegation_about_a_named_person():
    flagged = find_unattributed(
        [pair("What was Jensen Huang accused of?", "He was accused of smuggling chips.")]
    )
    assert len(flagged) == 1


def test_audit_accepts_attributed_allegation():
    ok = pair(
        "What did NPR report about Jensen Huang?", "Per NPR, Huang resigned amid a spy scandal."
    )
    assert find_unattributed([ok]) == []


def test_audit_ignores_ordinary_facts_and_non_person_topics():
    facts = [
        pair("When did Nvidia report Q1 results?", "20 May 2026."),
        pair(
            "What does Gemini 4 Neon score on the index?", "It scores 61 on the Intelligence Index."
        ),
    ]
    assert find_unattributed(facts) == []


def test_audit_treats_official_actions_as_facts_not_allegations():
    official = pair(
        "Which club sacked Michael Carrick?",
        "Manchester United announced the sacking in October 2026.",
    )
    assert find_unattributed([official]) == []


def test_per_cent_and_per_year_are_not_attribution():
    p = pair(
        "What was Jensen Huang accused of?", "He was accused of smuggling, up 40 per cent per year."
    )
    assert len(find_unattributed([p])) == 1


def test_a_bare_hedge_without_a_source_is_still_unattributed():
    p = pair("What did Gautam Gambhir allegedly do?", "He allegedly bullied a teammate.")
    assert len(find_unattributed([p])) == 1


# ---- audit v2: attribution may live in the question; named-actor verbs and source nouns count ----


def test_attribution_in_the_question_covers_a_bare_entity_answer():
    p = QAPair(
        question="Which Nvidia CEO was reported by CNN to have admitted an affair?",
        answer="Jensen Huang",
        kind="entity",
    )
    assert find_unattributed([p]) == []


@pytest.mark.parametrize(
    "answer",
    [
        "China's foreign ministry called the spying allegations baseless.",
        "The plaintiffs allege that Nvidia misled investors.",
        "Just Security argues the matter widened into a national security failure.",
        "Rep. Yvette Clarke suggested the White House knew for weeks.",
        "The complaint says Huang concealed the dependence on mining demand.",
    ],
)
def test_named_actor_verbs_and_source_nouns_count_as_attribution(answer):
    assert find_unattributed([pair("What was Jensen Huang accused of?", answer)]) == []


@pytest.mark.parametrize(
    "q, a",
    [
        (
            "What did Gautam Gambhir do?",
            "Gautam Gambhir's bullying behaviour predated his coaching role.",
        ),
        ("What was Jensen Huang accused of?", "He smuggled chips to China."),
        ("What did Gautam Gambhir allegedly do?", "He allegedly bullied a teammate."),
        ("What happened to Gautam Gambhir?", "He was found guilty of bullying."),
        (
            "What did Gautam Gambhir do?",
            "Gautam Gambhir called his teammates losers and bullied them.",
        ),
    ],
)
def test_bare_assertions_stay_flagged_after_loosening(q, a):
    assert len(find_unattributed([pair(q, a)])) == 1
