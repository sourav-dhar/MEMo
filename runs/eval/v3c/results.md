# Evaluation results

**date** 2026-12-08 · **executive** gemini-2.5-flash · **memory** runs/train/freshcorpus_v3c · **judge** claude-sonnet-5-5 · **audit judge** claude-opus-5-5 · **spend (USD)** {'eval': 0.0, 'judge': 0.497} · **adapter sha** adb7a1d9e862ed43 · **decoding** executive T=0.3 max 500 tok; memory T=0.1 max 200 tok; protocol T per paper Table 14; judge max 1200 tok, T 0.0 then 0.3 · **note** v3c = LoRA r=32, LR 2e-4, 10 epochs (issue #17). Baseline systems reuse the v2 run's predictions and verdicts (same executive, items, prompts).

41 answerable questions per system; 95% Wilson intervals. With this n, differences under ~15 points are not claimed as findings.

| system | judged acc | 95% CI | EM-contains | abstained | 1-hop | 2+ hop | hallucinates (unanswerable) | exec calls | mem calls | s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| `closed_book` | **0%** (0/41) | 0%-9% | 0% | 34 | 0% | 0% | 7% (1/15) | 1.0 | 0.0 | 0.9 |
| `bm25_rag` | **83%** (34/41) | 69%-91% | 5% | 1 | 81% | 85% | 20% (3/15) | 1.0 | 0.0 | 0.9 |
| `gold_docs` | **83%** (34/41) | 69%-91% | 5% | 1 | 81% | 85% | 20% (3/15) | 1.0 | 0.0 | 0.7 |
| `memory_alone` | **27%** (11/41) | 16%-42% | 0% | 0 | 29% | 25% | 93% (14/15) | 0.0 | 1.0 | 1.0 |
| `single_turn` | **20%** (8/41) | 10%-34% | 0% | 1 | 19% | 20% | 80% (12/15) | 2.0 | 2.3 | 1.8 |
| `full_protocol` | **22%** (9/41) | 12%-37% | 0% | 1 | 19% | 25% | 87% (13/15) | 5.1 | 3.6 | 4.5 |

## Hypotheses (pre-registered in docs/EVAL_HYPOTHESES.md)

| # | claim | verdict | evidence |
|---|---|---|---|
| H1 | full_protocol beats closed_book by >= 15 points | **met** | gap +22.0 points, McNemar p=0.004 |
| H2 | bm25_rag beats full_protocol | **met** | bm25_rag 83% vs full_protocol 22%, McNemar p=0.000 |
| H3 | full_protocol >= single_turn | **unresolved** | full_protocol 22% vs single_turn 20%, McNemar p=1.000 |
| H4 | full_protocol >= memory_alone | **unresolved** | full_protocol 22% vs memory_alone 27%, McNemar p=0.774 |
| H5 | for every memory system, 2+ hop accuracy < 1-hop accuracy | **not met** | memory_alone: 1-hop 29% vs 2+ 25%; single_turn: 1-hop 19% vs 2+ 20%; full_protocol: 1-hop 19% vs 2+ 25% |
| H6 | memory_alone hallucinates on >= 70% of unanswerable questions | **met** | 14/15 answered, 95% CI 70%-99% |
| H7 | closed_book scores < 15% | **met** | 0%, 95% CI 0%-9% |
| H8 | gold_docs >= every other system (ceiling) | **met** | no system scores higher |

## Judge agreement (Sonnet 5.5 vs Opus 5.5 on a fixed sample)

n=30 · raw agreement 97% · Cohen's kappa 0.95
