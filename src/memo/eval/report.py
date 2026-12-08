"""Aggregate verdicts into results, evaluate the pre-registered hypotheses, render markdown."""

from __future__ import annotations

from memo.eval.items import EvalItem
from memo.eval.metrics import contains_match, mcnemar_exact, wilson

ORDER = ["closed_book", "bm25_rag", "gold_docs", "memory_alone", "single_turn", "full_protocol"]
MEMORY_SYSTEMS = ["memory_alone", "single_turn", "full_protocol"]
ALPHA = 0.05
FLOOR = 0.10  # at or below this, differences are a handful of questions, not a finding


def _split(k: int, n: int) -> dict:
    return {"k": k, "n": n, "acc": k / n if n else 0.0}


def build_results(
    items: list[EvalItem],
    predictions: dict[str, dict[str, dict]],
    verdicts: dict[tuple[str, str], str],
    audit: dict | None = None,
    meta: dict | None = None,
) -> dict:
    ans = [i for i in items if i.kind == "answerable"]
    una = [i for i in items if i.kind == "unanswerable"]
    systems: dict[str, dict] = {}
    for name, recs in predictions.items():
        v = lambda item, name=name: verdicts.get((name, item.id), "judge_error")  # noqa: E731
        correct = [i for i in ans if v(i) == "correct"]
        n = len(ans)
        hops1 = [i for i in ans if i.hops <= 1]
        hops2 = [i for i in ans if i.hops >= 2]
        topics = sorted({i.topic for i in ans})
        answered = sum(v(i) == "answered" for i in una)
        every = [recs[i.id] for i in items if i.id in recs]
        systems[name] = {
            "n_answerable": n,
            "correct": len(correct),
            "acc": len(correct) / n if n else 0.0,
            "ci": wilson(len(correct), n),
            "em": sum(contains_match(i.gold, recs[i.id]["answer"]) for i in ans if i.id in recs) / n
            if n
            else 0.0,
            "abstained": sum(v(i) == "abstained" for i in ans),
            "judge_errors": sum(v(i) == "judge_error" for i in items),
            "by_hops": {
                "1": _split(sum(v(i) == "correct" for i in hops1), len(hops1)),
                "2+": _split(sum(v(i) == "correct" for i in hops2), len(hops2)),
            },
            "by_topic": {
                t: _split(
                    sum(v(i) == "correct" for i in ans if i.topic == t),
                    sum(i.topic == t for i in ans),
                )
                for t in topics
            },
            "unanswerable": {
                "n": len(una),
                "abstained": sum(v(i) == "abstained" for i in una),
                "answered": answered,
                "hallucination_rate": answered / len(una) if una else 0.0,
            },
            "exec_calls_mean": sum(r["exec_calls"] for r in every) / len(every) if every else 0.0,
            "mem_calls_mean": sum(r["mem_calls"] for r in every) / len(every) if every else 0.0,
            "seconds_mean": sum(r["seconds"] for r in every) / len(every) if every else 0.0,
        }

    pairs: dict[str, dict] = {}
    for a in systems:
        for b in systems:
            if a == b:
                continue
            only_a = sum(
                verdicts.get((a, i.id)) == "correct" and verdicts.get((b, i.id)) != "correct"
                for i in ans
            )
            only_b = sum(
                verdicts.get((b, i.id)) == "correct" and verdicts.get((a, i.id)) != "correct"
                for i in ans
            )
            pairs[f"{a}__vs__{b}"] = {"b": only_a, "c": only_b, "p": mcnemar_exact(only_a, only_b)}
    results = {"systems": systems, "pairs": pairs, "audit": audit, "meta": meta or {}}
    results["hypotheses"] = evaluate_hypotheses(results)
    return results


def _na(hid: str, text: str, missing: list[str]) -> dict:
    return {
        "id": hid,
        "text": text,
        "status": f"n/a (not run: {', '.join(missing)})",
        "evidence": "",
    }


def _h(hid: str, text: str, status: str, evidence: str) -> dict:
    return {"id": hid, "text": text, "status": status, "evidence": evidence}


def evaluate_hypotheses(results: dict) -> list[dict]:
    """Apply docs/EVAL_HYPOTHESES.md. A difference counts as *real* only when exact McNemar
    p < 0.05; a proportion threshold is judged on its Wilson interval, not the point estimate.
    Anything the data cannot settle is 'unresolved' - in both directions."""
    s, pairs = results["systems"], results["pairs"]
    out: list[dict] = []

    def need(hid: str, text: str, names: list[str]) -> bool:
        missing = [n for n in names if n not in s]
        if missing:
            out.append(_na(hid, text, missing))
        return not missing

    def comparative(hid: str, text: str, a: str, b: str) -> None:
        """Does a beat (or at least match) b? met/not met only when the difference is significant."""
        if not need(hid, text, [a, b]):
            return
        p = pairs[f"{a}__vs__{b}"]["p"]
        evidence = f"{a} {s[a]['acc']:.0%} vs {b} {s[b]['acc']:.0%}, McNemar p={p:.3f}"
        if max(s[a]["acc"], s[b]["acc"]) <= FLOOR:
            status, evidence = "unresolved (floor effect)", f"both at the floor: {evidence}"
        elif p < ALPHA:
            status = "met" if s[a]["acc"] > s[b]["acc"] else "not met"
        else:
            status = "unresolved"
        out.append(_h(hid, text, status, evidence))

    h1 = "full_protocol beats closed_book by >= 15 points"
    if need("H1", h1, ["full_protocol", "closed_book"]):
        gap = s["full_protocol"]["acc"] - s["closed_book"]["acc"]
        p = pairs["full_protocol__vs__closed_book"]["p"]
        status = "not met" if gap < 0.15 else "met" if p < ALPHA else "unresolved"
        out.append(_h("H1", h1, status, f"gap {gap * 100:+.1f} points, McNemar p={p:.3f}"))
    comparative("H2", "bm25_rag beats full_protocol", "bm25_rag", "full_protocol")
    comparative("H3", "full_protocol >= single_turn", "full_protocol", "single_turn")
    comparative("H4", "full_protocol >= memory_alone", "full_protocol", "memory_alone")

    # H5 is judged per memory system: a system at the floor shows nothing about hops and is
    # excluded, so it can neither pass nor fail the claim on the strength of a 0%-vs-0% tie.
    text5 = "for every memory system, 2+ hop accuracy < 1-hop accuracy"
    present = [m for m in MEMORY_SYSTEMS if m in s]
    if not present:
        out.append(_na("H5", text5, MEMORY_SYSTEMS))
    else:
        parts, verdicts = [], []
        for m in present:
            h1_, h2_ = s[m]["by_hops"]["1"], s[m]["by_hops"]["2+"]
            desc = f"{m}: 1-hop {h1_['acc']:.0%} vs 2+ {h2_['acc']:.0%}"
            if h1_["acc"] <= FLOOR:
                parts.append(desc + " (at floor, excluded)")
                continue
            lo1 = wilson(h1_["k"], h1_["n"])[0]
            hi2 = wilson(h2_["k"], h2_["n"])[1]
            if h2_["acc"] >= h1_["acc"]:
                verdicts.append("not met")
            elif hi2 < lo1:  # intervals do not overlap
                verdicts.append("met")
            else:
                verdicts.append("unresolved")
            parts.append(desc)
        if not verdicts:
            status = "unresolved (floor effect)"
        elif "not met" in verdicts:
            status = "not met"
        elif all(v == "met" for v in verdicts):
            status = "met"
        else:
            status = "unresolved"
        out.append(_h("H5", text5, status, "; ".join(parts)))

    h6 = "memory_alone hallucinates on >= 70% of unanswerable questions"
    if need("H6", h6, ["memory_alone"]):
        un = s["memory_alone"]["unanswerable"]
        lo, hi = wilson(un["answered"], un["n"])
        status = "met" if lo >= 0.70 else "not met" if hi < 0.70 else "unresolved"
        out.append(
            _h("H6", h6, status, f"{un['answered']}/{un['n']} answered, 95% CI {lo:.0%}-{hi:.0%}")
        )

    h7 = "closed_book scores < 15%"
    if need("H7", h7, ["closed_book"]):
        cb = s["closed_book"]
        lo, hi = cb["ci"]
        status = "met" if hi < 0.15 else "not met" if lo >= 0.15 else "unresolved"
        out.append(_h("H7", h7, status, f"{cb['acc']:.0%}, 95% CI {lo:.0%}-{hi:.0%}"))

    h8 = "gold_docs >= every other system (ceiling)"
    if need("H8", h8, ["gold_docs"]):
        higher = [n for n in s if n != "gold_docs" and s[n]["acc"] > s["gold_docs"]["acc"]]
        beaten = [n for n in higher if pairs[f"{n}__vs__gold_docs"]["p"] < ALPHA]
        if beaten:
            status, ev = "not met", f"significantly beaten by {', '.join(beaten)}"
        elif higher:
            status, ev = "unresolved", f"nominally below {', '.join(higher)}, not significantly"
        else:
            status, ev = "met", "no system scores higher"
        out.append(_h("H8", h8, status, ev))
    return sorted(out, key=lambda h: h["id"])


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def render_markdown(results: dict) -> str:
    s = results["systems"]
    names = [n for n in ORDER if n in s] + sorted(n for n in s if n not in ORDER)
    meta = results.get("meta", {})
    lines = ["# Evaluation results", ""]
    if meta:
        lines += [" · ".join(f"**{k}** {v}" for k, v in meta.items()), ""]
    n = next(iter(s.values()))["n_answerable"] if s else 0
    lines += [
        f"{n} answerable questions per system; 95% Wilson intervals. With this n, differences under "
        "~15 points are not claimed as findings.",
        "",
        "| system | judged acc | 95% CI | EM-contains | abstained | 1-hop | 2+ hop | hallucinates (unanswerable) | exec calls | mem calls | s/q |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        r = s[name]
        lines.append(
            f"| `{name}` | **{_pct(r['acc'])}** ({r['correct']}/{r['n_answerable']}) "
            f"| {_pct(r['ci'][0])}-{_pct(r['ci'][1])} | {_pct(r['em'])} | {r['abstained']} "
            f"| {_pct(r['by_hops']['1']['acc'])} | {_pct(r['by_hops']['2+']['acc'])} "
            f"| {_pct(r['unanswerable']['hallucination_rate'])} ({r['unanswerable']['answered']}/{r['unanswerable']['n']}) "
            f"| {r['exec_calls_mean']:.1f} | {r['mem_calls_mean']:.1f} | {r['seconds_mean']:.1f} |"
        )
    errs = {n_: s[n_]["judge_errors"] for n_ in names if s[n_]["judge_errors"]}
    if errs:
        lines += ["", f"> Judge errors (counted as not correct): {errs}"]
    lines += [
        "",
        "## Hypotheses (pre-registered in docs/EVAL_HYPOTHESES.md)",
        "",
        "| # | claim | verdict | evidence |",
        "|---|---|---|---|",
    ]
    for h in results["hypotheses"]:
        lines.append(f"| {h['id']} | {h['text']} | **{h['status']}** | {h['evidence']} |")
    audit = results.get("audit")
    if audit:
        lines += [
            "",
            "## Judge agreement (Sonnet 5.5 vs Opus 5.5 on a fixed sample)",
            "",
            f"n={audit['n']} · raw agreement {audit['agreement']:.0%} · Cohen's kappa {audit['kappa']:.2f}",
        ]
        if audit["agreement"] < 0.8:
            lines += [
                "",
                "> ⚠ **Judge agreement below 0.8**: treat the judged numbers as unreliable and lean on EM-contains.",
            ]
    return "\n".join(lines) + "\n"
