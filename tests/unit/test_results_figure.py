import json
import xml.dom.minidom as minidom
from pathlib import Path

from memo.eval.figure import render_results_svg

RESULTS = json.loads(
    (Path(__file__).resolve().parents[2] / "runs" / "eval" / "v3c" / "results.json").read_text()
)


def test_figure_is_valid_svg_and_names_every_system_with_its_numbers():
    svg = render_results_svg(RESULTS)
    minidom.parseString(svg)  # well-formed XML
    for name in [
        "closed_book",
        "memory_alone",
        "single_turn",
        "full_protocol",
        "bm25_rag",
        "gold_docs",
    ]:
        assert name.replace("_", " ") in svg or name in svg
    assert "83%" in svg and "22%" in svg and "0%" in svg
    assert "9/41" in svg and "34/41" in svg


def test_figure_states_the_headline_comparison_from_the_data_not_hard_coded():
    svg = render_results_svg(RESULTS)
    assert "+22 points" in svg and "p = 0.004" in svg
    changed = json.loads(json.dumps(RESULTS))
    changed["systems"]["full_protocol"]["acc"] = 0.5
    changed["systems"]["full_protocol"]["correct"] = 20
    changed["pairs"]["full_protocol__vs__closed_book"]["p"] = 0.0001
    assert "+50 points" in render_results_svg(changed)


def test_bars_never_leave_the_plot_area():
    svg = render_results_svg(RESULTS)
    import re

    widths = [float(w) for w in re.findall(r'class="bar" [^>]*width="([\d.]+)"', svg)]
    assert widths and max(widths) <= 480.0 + 1e-6
