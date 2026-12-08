import math

import pytest

from memo.eval.metrics import (
    cohens_kappa,
    contains_match,
    mcnemar_exact,
    normalize_text,
    wilson,
)


def test_wilson_matches_known_values():
    lo, hi = wilson(20, 40)  # textbook: 20/40 at 95% -> (0.3520, 0.6480)
    assert lo == pytest.approx(0.3520, abs=0.001) and hi == pytest.approx(0.6480, abs=0.001)


def test_wilson_handles_extremes_without_leaving_0_1():
    assert wilson(0, 41)[0] == 0.0 and 0.0 < wilson(0, 41)[1] < 0.15
    assert wilson(41, 41)[1] == 1.0 and 0.85 < wilson(41, 41)[0] < 1.0
    assert wilson(0, 0) == (0.0, 1.0)  # no data: maximally uncertain, never a crash


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 * 0.5**10)  # 0.001953125
    assert mcnemar_exact(0, 10) == mcnemar_exact(10, 0)  # symmetric


def test_kappa_perfect_chance_and_degenerate():
    assert cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohens_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    # both raters use a single label: chance agreement is 1, kappa undefined -> report 1.0 if equal
    assert cohens_kappa(["a", "a"], ["a", "a"]) == 1.0
    assert math.isnan(cohens_kappa([], []))


def test_normalize_text_is_case_punctuation_and_article_insensitive():
    assert normalize_text("The  Harvey C. Jones!") == "harvey c jones"


@pytest.mark.parametrize(
    "gold, pred, expected",
    [
        ("Harvey C. Jones", "Nvidia named harvey c jones as chair.", True),
        ("Como", "It was Atletico Madrid.", False),
        ("Akbank, Forlex and Petrobras", "Akbank, Forlex and Petrobras", True),
        ("Alibaba; April", "Alibaba launched it in April 2026", True),  # all ';' parts required
        ("Alibaba; April", "Alibaba launched it in May", False),
        ("", "anything", False),  # an empty gold must never "match"
    ],
)
def test_contains_match(gold, pred, expected):
    assert contains_match(gold, pred) is expected
