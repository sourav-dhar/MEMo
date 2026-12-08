# Evaluation results

**date** 2026-12-08 · **executive** gemini-2.5-flash · **memory** n/a · **judge** claude-sonnet-5-5 · **audit judge** claude-opus-5-5 · **spend (USD)** {'eval': 0.0, 'judge': 0.366}

41 answerable questions per system; 95% Wilson intervals. With this n, differences under ~15 points are not claimed as findings.

| system | judged acc | 95% CI | EM-contains | abstained | 1-hop | 2+ hop | hallucinates (unanswerable) | exec calls | mem calls | s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| `closed_book` | **0%** (0/41) | 0%-9% | 0% | 34 | 0% | 0% | 7% (1/15) | 1.0 | 0.0 | 0.9 |
| `bm25_rag` | **83%** (34/41) | 69%-91% | 5% | 1 | 81% | 85% | 7% (1/15) | 1.0 | 0.0 | 0.9 |
| `gold_docs` | **85%** (35/41) | 72%-93% | 5% | 1 | 86% | 85% | 7% (1/15) | 1.0 | 0.0 | 0.7 |

> Judge errors (counted as not correct): {'gold_docs': 1}

## Hypotheses (pre-registered in docs/EVAL_HYPOTHESES.md)

| # | claim | verdict | evidence |
|---|---|---|---|
| H1 | full_protocol beats closed_book by >= 15 points | **n/a (not run: full_protocol)** |  |
| H2 | bm25_rag beats full_protocol | **n/a (not run: full_protocol)** |  |
| H3 | full_protocol >= single_turn | **n/a (not run: full_protocol, single_turn)** |  |
| H4 | full_protocol >= memory_alone | **n/a (not run: full_protocol, memory_alone)** |  |
| H5 | for every memory system, 2+ hop accuracy < 1-hop accuracy | **n/a (not run: memory_alone, single_turn, full_protocol)** |  |
| H6 | memory_alone hallucinates on >= 70% of unanswerable questions | **n/a (not run: memory_alone)** |  |
| H7 | closed_book scores < 15% | **met** | 0% |
| H8 | gold_docs >= every other system (ceiling) | **met** | no system beats it |
