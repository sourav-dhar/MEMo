# Evaluation results

**date** 2026-12-08 · **executive** gemini-2.5-flash · **memory** runs/train/freshcorpus_v2 · **judge** claude-sonnet-5-5 · **audit judge** claude-opus-5-5 · **spend (USD)** {'eval': 0.0, 'judge': 0.446} · **adapter sha** d056d206cf43a1db · **decoding** executive T=0.3 max 500 tok; memory T=0.1 max 200 tok; protocol T per paper Table 14; judge max 1200 tok, T 0.0 then 0.3 · **note** v2 = memory trained with LoRA LR 2e-5 (a recipe error: the paper's LoRA rate is 2e-4, see #17). It recalls only 8% of its own training questions, so memory rows measure under-training, not MeMo.

41 answerable questions per system; 95% Wilson intervals. With this n, differences under ~15 points are not claimed as findings.

| system | judged acc | 95% CI | EM-contains | abstained | 1-hop | 2+ hop | hallucinates (unanswerable) | exec calls | mem calls | s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| `closed_book` | **0%** (0/41) | 0%-9% | 0% | 34 | 0% | 0% | 7% (1/15) | 1.0 | 0.0 | 0.9 |
| `bm25_rag` | **83%** (34/41) | 69%-91% | 5% | 1 | 81% | 85% | 20% (3/15) | 1.0 | 0.0 | 0.9 |
| `gold_docs` | **83%** (34/41) | 69%-91% | 5% | 1 | 81% | 85% | 20% (3/15) | 1.0 | 0.0 | 0.7 |
| `memory_alone` | **2%** (1/41) | 0%-13% | 0% | 0 | 5% | 0% | 100% (15/15) | 0.0 | 1.0 | 1.1 |
| `single_turn` | **2%** (1/41) | 0%-13% | 0% | 3 | 5% | 0% | 80% (12/15) | 2.0 | 2.3 | 3.3 |
| `full_protocol` | **2%** (1/41) | 0%-13% | 0% | 1 | 5% | 0% | 87% (13/15) | 5.1 | 3.5 | 5.7 |

## Hypotheses (pre-registered in docs/EVAL_HYPOTHESES.md)

| # | claim | verdict | evidence |
|---|---|---|---|
| H1 | full_protocol beats closed_book by >= 15 points | **not met** | gap +2.4 points, McNemar p=1.000 |
| H2 | bm25_rag beats full_protocol | **met** | bm25_rag 83% vs full_protocol 2%, McNemar p=0.000 |
| H3 | full_protocol >= single_turn | **unresolved (floor effect)** | both at the floor: full_protocol 2% vs single_turn 2%, McNemar p=1.000 |
| H4 | full_protocol >= memory_alone | **unresolved (floor effect)** | both at the floor: full_protocol 2% vs memory_alone 2%, McNemar p=1.000 |
| H5 | for every memory system, 2+ hop accuracy < 1-hop accuracy | **unresolved (floor effect)** | memory_alone: 1-hop 5% vs 2+ 0% (at floor, excluded); single_turn: 1-hop 5% vs 2+ 0% (at floor, excluded); full_protocol: 1-hop 5% vs 2+ 0% (at floor, excluded) |
| H6 | memory_alone hallucinates on >= 70% of unanswerable questions | **met** | 15/15 answered, 95% CI 80%-100% |
| H7 | closed_book scores < 15% | **met** | 0%, 95% CI 0%-9% |
| H8 | gold_docs >= every other system (ceiling) | **met** | no system scores higher |

## Judge agreement (Sonnet 5.5 vs Opus 5.5 on a fixed sample)

n=30 · raw agreement 97% · Cohen's kappa 0.95
