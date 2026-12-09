# Evaluation results

**date** 2026-12-09 · **executive** gemini-2.5-flash · **memory** runs/train/freshcorpus_div_s42_e10 · **judge** claude-sonnet-5-5 · **audit judge** claude-opus-5-5 · **spend (USD)** {'eval': 0.0, 'judge': 0.135} · **adapter sha** de02b133ba35db82 · **decoding** executive T=0.3 max 500 tok; memory T=0.1 max 200 tok; protocol T per paper Table 14; judge max 1200 tok, T 0.0 then 0.3

41 answerable questions per system; 95% Wilson intervals. With this n, differences under ~15 points are not claimed as findings.

| system | judged acc | 95% CI | EM-contains | abstained | 1-hop | 2+ hop | hallucinates (unanswerable) | exec calls | mem calls | s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| `memory_alone` | **46%** (19/41) | 32%-61% | 7% | 0 | 48% | 45% | 93% (14/15) | 0.0 | 1.0 | 1.1 |

## Hypotheses (pre-registered in docs/EVAL_HYPOTHESES.md)

| # | claim | verdict | evidence |
|---|---|---|---|
| H1 | full_protocol beats closed_book by >= 15 points | **n/a (not run: full_protocol, closed_book)** |  |
| H2 | bm25_rag beats full_protocol | **n/a (not run: bm25_rag, full_protocol)** |  |
| H3 | full_protocol >= single_turn | **n/a (not run: full_protocol, single_turn)** |  |
| H4 | full_protocol >= memory_alone | **n/a (not run: full_protocol)** |  |
| H5 | for every memory system, 2+ hop accuracy < 1-hop accuracy | **unresolved** | memory_alone: 1-hop 48% vs 2+ 45% |
| H6 | memory_alone hallucinates on >= 70% of unanswerable questions | **met** | 14/15 answered, 95% CI 70%-99% |
| H7 | closed_book scores < 15% | **n/a (not run: closed_book)** |  |
| H8 | gold_docs >= every other system (ceiling) | **n/a (not run: gold_docs)** |  |
