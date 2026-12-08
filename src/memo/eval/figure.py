"""Editorial results plate (SVG) generated from results.json, so the figure cannot drift from
the numbers. Style matches assets/banner.svg: ink on paper, Playfair, one accent colour."""

from __future__ import annotations

import base64
from pathlib import Path

PAPER, INK, SEC, ACC = "#f6f1e7", "#1c1a17", "#6b6253", "#c73e1d"
ROWS = ["closed_book", "memory_alone", "single_turn", "full_protocol", "bm25_rag", "gold_docs"]
SUB = {
    "closed_book": "the executive alone",
    "memory_alone": "the trained memory, asked directly",
    "single_turn": "executive + memory, one round",
    "full_protocol": "the paper's three-stage protocol",
    "bm25_rag": "top-5 documents in context",
    "gold_docs": "the right documents (a ceiling)",
}
MEMORY = {"memory_alone", "single_turn", "full_protocol"}
X0, WIDTH = 330, 480.0  # plot left edge and the width that means 100%
FONT_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"


def _font_face(file: str, family: str, weight: int, style: str) -> str:
    path = FONT_DIR / file
    if not path.exists():  # fall back to Georgia when the vendored subset is unavailable
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return (
        f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:{style};"
        f"src:url(data:font/woff2;base64,{data}) format('woff2');}}"
    )


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def render_results_svg(results: dict) -> str:
    s, pairs = results["systems"], results["pairs"]
    rows = [r for r in ROWS if r in s]
    height = 108 + 52 * len(rows) + 86
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{height}" viewBox="0 0 980 {height}">',
        "<defs><style>",
        _font_face("pf800.woff2", "PFDisp", 800, "normal"),
        _font_face("pf500.woff2", "PFText", 500, "normal"),
        _font_face("pfi500.woff2", "PFItal", 500, "italic"),
        f".folio{{font:10px Georgia,serif;letter-spacing:3px;fill:{SEC};}}"
        f".name{{font:15px 'PFText',Georgia,serif;fill:{INK};}}"
        f".sub{{font:italic 11.5px 'PFItal',Georgia,serif;fill:{SEC};}}"
        f".val{{font:13px Georgia,serif;fill:{INK};}}"
        f".axis{{font:10px Georgia,serif;fill:{SEC};}}"
        f".cap{{font:italic 12.5px 'PFItal',Georgia,serif;fill:{SEC};}}"
        f".head{{font:21px 'PFText',Georgia,serif;fill:{INK};}}",
        "</style></defs>",
        f'<rect width="980" height="{height}" fill="{PAPER}"/>',
        f'<rect x="40" y="30" width="900" height="0.75" fill="{INK}"/>',
        '<text class="folio" x="40" y="54">WHAT EACH SYSTEM GETS RIGHT</text>',
        '<text class="folio" x="940" y="54" text-anchor="end">41 HELD-OUT QUESTIONS · SONNET 5.5 JUDGE</text>',
    ]
    top = 108
    # axis: hairlines at 0/25/50/75/100
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        x = X0 + frac * WIDTH
        out.append(
            f'<line x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" y2="{top + 52 * len(rows) - 8}" '
            f'stroke="{INK}" stroke-opacity="{0.45 if frac == 0 else 0.14}" stroke-width="0.75"/>'
        )
        out.append(
            f'<text class="axis" x="{x:.1f}" y="{top - 20}" text-anchor="middle">{int(frac * 100)}%</text>'
        )
    for i, name in enumerate(rows):
        r = s[name]
        y = top + 52 * i
        w = max(0.0, min(1.0, r["acc"])) * WIDTH
        lo, hi = r["ci"]
        mid = y + 16
        label = name.replace("_", " ")
        if name == "gold_docs":
            fill = f'fill="none" stroke="{INK}" stroke-width="1.2"'
        else:
            colour = ACC if name in MEMORY else INK
            opacity = "1" if name in MEMORY else "0.82"
            fill = f'fill="{colour}" fill-opacity="{opacity}"'
        out.append(f'<text class="name" x="40" y="{y + 12}">{label}</text>')
        out.append(f'<text class="sub" x="40" y="{y + 29}">{SUB[name]}</text>')
        out.append(f'<rect class="bar" x="{X0}" y="{y + 2}" width="{w:.1f}" height="28" {fill}/>')
        xl, xh = X0 + lo * WIDTH, X0 + hi * WIDTH
        # whiskers get a paper-coloured halo so they stay legible over dark and red bars
        whisker = (
            f'<line x1="{xl:.1f}" y1="{mid}" x2="{xh:.1f}" y2="{mid}"/>'
            f'<line x1="{xl:.1f}" y1="{mid - 5}" x2="{xl:.1f}" y2="{mid + 5}"/>'
            f'<line x1="{xh:.1f}" y1="{mid - 5}" x2="{xh:.1f}" y2="{mid + 5}"/>'
        )
        out.append(f'<g stroke="{PAPER}" stroke-width="3.6">{whisker}</g>')
        out.append(f'<g stroke="{INK}" stroke-width="1.1">{whisker}</g>')
        vx = max(X0 + w, xh) + 12
        out.append(
            f'<text class="val" x="{vx:.1f}" y="{mid + 4}"><tspan font-weight="bold">{_pct(r["acc"])}</tspan> '
            f'<tspan fill="{SEC}">({r["correct"]}/{r["n_answerable"]})</tspan></text>'
        )
    y_end = top + 52 * len(rows)
    out.append(
        f'<line x1="40" y1="{y_end + 6}" x2="940" y2="{y_end + 6}" stroke="{INK}" stroke-opacity="0.5" stroke-width="0.75"/>'
    )
    caps = []
    if "full_protocol" in s and "closed_book" in s:
        gap = round((s["full_protocol"]["acc"] - s["closed_book"]["acc"]) * 100)
        p = pairs["full_protocol__vs__closed_book"]["p"]
        caps.append(
            f"Memory adds {gap:+d} points over the executive alone ({_p(p)}).".replace(
                "adds +", "adds +"
            )
        )
    if "bm25_rag" in s and "full_protocol" in s:
        lead = round((s["bm25_rag"]["acc"] - s["full_protocol"]["acc"]) * 100)
        caps.append(f"Plain retrieval still leads by {lead} points on a corpus this small.")
    caps_text = " ".join(caps)
    out.append(
        f'<text class="cap" x="490" y="{y_end + 34}" text-anchor="middle">Fig. 3 — {caps_text}</text>'
    )
    out.append(
        f'<text class="cap" x="490" y="{y_end + 54}" text-anchor="middle">Bars are judged accuracy; whiskers are 95% Wilson intervals. '
        f"Red marks systems that use the trained memory.</text>"
    )
    out.append("</svg>")
    return "\n".join(x for x in out if x)
