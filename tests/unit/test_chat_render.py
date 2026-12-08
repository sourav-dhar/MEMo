from memo.executive.protocol import Transcript, Turn
from memo.executive.render import render_markdown, render_text


def sample() -> Transcript:
    return Transcript(
        question="Who replaced Jensen Huang as Nvidia CEO?",
        answer="Per NPR, the board named an interim successor.",
        entity="Nvidia",
        confirmed=True,
        turns=[
            Turn(1, "executive", "Who is Jensen Huang?"),
            Turn(1, "memory", "Jensen Huang is Nvidia's co-founder."),
            Turn(2, "executive", "Which company did he lead?"),
            Turn(2, "memory", ""),
            Turn(3, "executive", "Who succeeded him?"),
            Turn(3, "memory", "An interim CEO was named."),
        ],
    )


def test_transcript_renders_stages_and_answer():
    out = render_text(sample())

    assert "Grounding" in out and "Entity identification" in out and "Answer seeking" in out
    assert out.index("Grounding") < out.index("Entity identification") < out.index("Answer seeking")
    assert "executive" in out and "memory" in out
    assert "Jensen Huang is Nvidia's co-founder." in out
    assert "(no answer)" in out, "an empty memory reply must be shown, not hidden"
    assert "Nvidia" in out and "confirmed" in out
    assert out.rstrip().endswith("Per NPR, the board named an interim successor.")


def test_unconfirmed_entity_is_labelled_as_a_guess():
    t = sample()
    t.confirmed = False
    assert "best guess" in render_text(t)


def test_markdown_transcript_quotes_each_turn():
    md = render_markdown(sample())

    assert md.startswith("# Who replaced Jensen Huang as Nvidia CEO?")
    assert "> **Memory.** Jensen Huang is Nvidia's co-founder." in md
    assert "**Answer.** Per NPR" in md
