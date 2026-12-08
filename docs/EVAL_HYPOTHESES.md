# Hypotheses (written and committed before the first full evaluation run)

Each states the direction, a threshold, and what would falsify it. The first spot check (4 hand
picked questions, 2/4 correct) informed these; it is not part of the evidence.

Prior context: [memo-vs-rag](https://github.com/FareedKhan-dev/memo-vs-rag) found agentic RAG beat
a trained 1.5B memory on MuSiQue exact match. We expect to see the same here for plain BM25 RAG,
because our corpus is small enough for retrieval to be easy.

| # | Prediction | Falsified if |
|---|---|---|
| H1 | `full_protocol` beats `closed_book` by >= 15 points of judged accuracy on answerable questions (post-cutoff news the executive cannot know) | the gap is < 15 points |
| H2 | `bm25_rag` beats `full_protocol` on judged accuracy (retrieval wins on a corpus this small) | `full_protocol` >= `bm25_rag` |
| H3 | `full_protocol` >= `single_turn` (the paper's structure helps), by any margin | `single_turn` is strictly higher |
| H4 | `full_protocol` >= `memory_alone` (the executive adds value over asking the memory raw) | `memory_alone` is strictly higher |
| H5 | For every memory-based system, 2+ hop accuracy < 1-hop accuracy | any memory system scores >= on 2+ hop |
| H6 | `memory_alone` hallucinates (answers) on >= 70% of unanswerable questions: a memory trained only on answerable reflections cannot abstain | it abstains on > 30% |
| H7 | `closed_book` scores < 15% (little guessable without the corpus) | it scores >= 15% |
| H8 | `gold_docs` >= every other system (it is a ceiling) | any system beats it |

With n=41 we will only call a difference "real" when the Wilson intervals do not overlap or the
exact McNemar p < 0.05. Otherwise the verdict is reported as *unresolved*, as in memo-vs-rag.
