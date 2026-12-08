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


def evaluate_hypotheses(results: dict) -> list[dict]:
    """Apply the thresholds fixed in docs/EVAL_HYPOTHESES.md. Comparative claims whose direction
    holds but whose exact McNemar p >= 0.05 are 'unresolved', never 'met'."""
    s, pairs = results["systems"], results["pairs"]
    out: list[dict] = []

    def need(hid, text, names):
        missing = [n for n in names if n not in s]
        if missing:
            out.append(_na(hid, text, missing))
        return not missing

    def comparative(hid, text, a, b, strict):
        """a >= b (or a > b when strict) in direction, resolved only if p < ALPHA."""
        if not need(hid, text, [a, b]):
            return
        diff = s[a]["acc"] - s[b]["acc"]
        holds = diff > 0 if strict else diff >= 0
        p = pairs[f"{a}__vs__{b}"]["p"]
        evidence = f"{a} {s[a]['acc']:.0%} vs {b} {s[b]['acc']:.0%}, McNemar p={p:.3f}"
        if max(s[a]["acc"], s[b]["acc"]) <= FLOOR:
            status, evidence = "unresolved (floor effect)", f"both at the floor: {evidence}"
        elif not holds:
            status = "not met"
        elif strict and p >= ALPHA:
            status = "unresolved"
        else:
            status = "met"
        out.append({"id": hid, "text": text, "status": status, "evidence": evidence})

    if need(
        "H1", "full_protocol beats closed_book by >= 15 points", ["full_protocol", "closed_book"]
    ):
        gap = s["full_protocol"]["acc"] - s["closed_book"]["acc"]
        out.append(
            {
                "id": "H1",
                "text": "full_protocol beats closed_book by >= 15 points",
                "status": "met" if gap >= 0.15 else "not met",
                "evidence": f"gap {gap * 100:+.1f} points",
            }
        )
    comparative("H2", "bm25_rag beats full_protocol", "bm25_rag", "full_protocol", strict=True)
    comparative("H3", "full_protocol >= single_turn", "full_protocol", "single_turn", strict=False)
    comparative(
        "H4", "full_protocol >= memory_alone", "full_protocol", "memory_alone", strict=False
    )

    present = [m for m in MEMORY_SYSTEMS if m in s]
    text5 = "for every memory system, 2+ hop accuracy < 1-hop accuracy"
    if not present:
        out.append(_na("H5", text5, MEMORY_SYSTEMS))
    else:
        ev = "; ".join(
            f"{m}: 1-hop {s[m]['by_hops']['1']['acc']:.0%} vs 2+ {s[m]['by_hops']['2+']['acc']:.0%}"
            for m in present
        )
        if all(s[m]["by_hops"]["1"]["acc"] <= FLOOR for m in present):
            status = "unresolved (floor effect)"
        else:
            ok = all(s[m]["by_hops"]["2+"]["acc"] < s[m]["by_hops"]["1"]["acc"] for m in present)
            status = "met" if ok else "not met"
        out.append({"id": "H5", "text": text5, "status": status, "evidence": ev})

    if need(
        "H6", "memory_alone hallucinates on >= 70% of unanswerable questions", ["memory_alone"]
    ):
        rate = s["memory_alone"]["unanswerable"]["hallucination_rate"]
        out.append(
            {
                "id": "H6",
                "text": "memory_alone hallucinates on >= 70% of unanswerable questions",
                "status": "met" if rate >= 0.70 else "not met",
                "evidence": f"{rate:.0%} answered",
            }
        )
    if need("H7", "closed_book scores < 15%", ["closed_book"]):
        acc = s["closed_book"]["acc"]
        out.append(
            {
                "id": "H7",
                "text": "closed_book scores < 15%",
                "status": "met" if acc < 0.15 else "not met",
                "evidence": f"{acc:.0%}",
            }
        )
    if need("H8", "gold_docs >= every other system (ceiling)", ["gold_docs"]):
        beaten_by = [n for n in s if n != "gold_docs" and s[n]["acc"] > s["gold_docs"]["acc"]]
        out.append(
            {
                "id": "H8",
                "text": "gold_docs >= every other system (ceiling)",
                "status": "not met" if beaten_by else "met",
                "evidence": f"beaten by {', '.join(beaten_by)}"
                if beaten_by
                else "no system beats it",
            }
        )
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
