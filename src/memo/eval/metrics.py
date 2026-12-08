"""Small, dependency-free statistics used by the eval report."""

from __future__ import annotations

import math
import re


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion. Well-behaved at 0/n and n/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts (b: A right/B wrong, c: reverse)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def cohens_kappa(a: list[str], b: list[str]) -> float:
    """Chance-corrected agreement between two raters over the same items."""
    if not a:
        return float("nan")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


_ARTICLES = {"a", "an", "the"}


def normalize_text(s: str) -> str:
    words = re.findall(r"[a-z0-9]+", s.lower())
    return " ".join(w for w in words if w not in _ARTICLES)


def contains_match(gold: str, pred: str) -> bool:
    """Judge-free crude check: every ';'-separated part of the gold appears in the prediction."""
    parts = [normalize_text(p) for p in gold.split(";")]
    parts = [p for p in parts if p]
    if not parts:
        return False
    haystack = " " + normalize_text(pred) + " "
    return all(f" {p} " in haystack for p in parts)


def token_overlap(gold: str, out: str) -> float:
    """Jaccard similarity of normalised token sets."""
    g, o = set(normalize_text(gold).split()), set(normalize_text(out).split())
    return len(g & o) / len(g | o) if g | o else 0.0
