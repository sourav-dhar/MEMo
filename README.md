<img src="assets/banner.svg" alt="MEMo — Memory as a Model. The corpus moves into a small model's weights, and the frozen executive simply learns to ask better questions." width="100%"/>

<div align="center">

[![CI](https://github.com/sourav-dhar/MEMo/actions/workflows/ci.yml/badge.svg)](https://github.com/sourav-dhar/MEMo/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/the_paper-arXiv_2605.15156-1c1a17?style=flat-square&labelColor=f6f1e7&color=c73e1d)](https://arxiv.org/abs/2605.15156)
[![Compute](https://img.shields.io/badge/compute-Modal,_~%241.6_spent-1c1a17?style=flat-square&labelColor=f6f1e7&color=1c1a17)](docs/experiments/001-lora-recipe.md)
[![License](https://img.shields.io/badge/license-MIT-1c1a17?style=flat-square&labelColor=f6f1e7&color=1c1a17)](LICENSE)
[![Status](https://img.shields.io/badge/issue_no.-003_·_first_results-1c1a17?style=flat-square&labelColor=f6f1e7&color=1c1a17)](#iii--what-we-found-so-far)

*A from-scratch reproduction of* [MEMO: Memory as a Model](https://arxiv.org/abs/2605.15156) *at one-thousandth of the paper's compute — pre-registered hypotheses, a blind judge, and the failures left in.*

</div>

<br/>

<div align="center">

**In this issue**

[I · The premise](#i--the-premise) · [II · The method](#ii--the-method) · [III · What we found so far](#iii--what-we-found-so-far) · [IV · The roadmap](#iv--the-roadmap) · [V · Run it](#v--run-it) · [VI · Field notes](#vi--field-notes) · [Colophon](#colophon)

</div>

<br/>

---

## I · The premise

Retrieval systems fetch text chunks and hope the right ones land in context. Fine-tuning rewrites an enormous model's brain for every corpus update. MeMo proposes a third thing: **put the knowledge in a second, small model, and let the big one stay exactly as it is.**

A *generator* LLM distills a corpus into *reflections* — thousands of self-contained question–answer pairs capturing facts, entities, and cross-document connections. A *memory* model of modest size (here 1.5 billion parameters) is fine-tuned until those reflections live in its weights. At inference, a frozen *executive* LLM answers user queries by interrogating the memory in plain language through a structured, three-stage protocol.

The consequences are the interesting part. The executive needs no weights, no gradients, no logits — a closed-source API works. Retrieval cost is independent of corpus size. There is no vector index to maintain, no context window to stuff, and no catastrophic forgetting, because nothing that knew anything is ever retrained.

| | RAG / in-context | Fine-tune the LLM | Latent memory | MeMo |
|---|:---:|:---:|:---:|:---:|
| Base LLM stays frozen | yes | no | yes | yes |
| No retrieval index | no | yes | yes | yes |
| Works with closed APIs | yes | no | no | yes |
| No catastrophic forgetting | yes | no | yes | yes |
| Constant-size memory | no | yes | no | yes |
| Transfers across LLMs | partly | no | no | yes |

<sub><i>Adapted from Table 1 of the paper. Latent memory: AutoCompressor, Gist tokens, ICAE.</i></sub>

## II · The method

The generator works in five steps: direct and indirect fact extraction, consolidation of related facts, verification that every pair stands alone without its source text, entity surfacing to defeat the reversal curse, and — last and most important — cross-document synthesis. The paper's own leave-one-out ablation shows that fifth step is the load-bearing wall: remove it and NarrativeQA accuracy collapses from 24.0 to 6.4 percent.

<img src="assets/protocol.svg" alt="Fig. 2 — The structured multi-turn protocol: grounding, entity identification, synthesis." width="100%"/>

The corpus here is **FreshCorpus**: 60 documents of news from the last two months (Manchester United and the Premier League, Nvidia and the Jensen Huang hearings, Indian cricket and the Gambhir controversy, and AI releases) — events no model's training data can contain, so a correct answer has to come from the memory. Claims about real people are attributed to a named outlet, allegations are labelled as allegations, and every document was reviewed by a person. The rules are in [`docs/FRESHCORPUS_RULES.md`](docs/FRESHCORPUS_RULES.md).

<img src="assets/pullquote.svg" alt="The executive is never trained. When a stronger mind arrives, the memory simply answers to it." width="100%"/>

## III · What we found so far

Six systems answered the same 41 held-out questions, graded blind by Claude Sonnet 5.5 and spot-checked by Claude Opus 5.5 (97% agreement, Cohen's kappa 0.95). The rubric and eight falsifiable hypotheses were [committed before any results existed](docs/EVAL_HYPOTHESES.md), and the report evaluates them in code.

<img src="assets/results.svg" alt="Fig. 3 — Judged accuracy of six systems on 41 held-out questions. Closed book 0%, memory alone 27%, single turn 20%, full protocol 22%, BM25 RAG 83%, gold documents 83%." width="100%"/>

**The memory adds real knowledge.** The executive alone answers none of the 41 questions — it cannot know what happened in December 2026 — and says so 34 times. With the memory behind it, it gets 22% right: **+22 points, McNemar p = 0.004**. The trained memory, asked directly, reaches 27% with the first recipe, and about **40%** (46% and 34% on two seeds) once it is trained on 2.7× more varied reflections for enough passes.

**Retrieval still wins here, by a lot.** BM25 over the same 60 documents scores 83%. That matches the one careful reproduction already in the wild ([memo-vs-rag](https://github.com/FareedKhan-dev/memo-vs-rag)): on a corpus this small, retrieval is easy. The case for MeMo rests on axes this study has not tested yet — noise robustness, corpus size, no index to maintain.

**The three-stage protocol did not beat asking the memory directly** (22% against 27%, p = 0.77, unresolved). At this memory quality the memory is the bottleneck, so this is not evidence against the paper, whose memory was far stronger.

**A small memory hallucinates instead of abstaining.** On 15 questions the corpus cannot answer, the memory alone invents an answer 93% of the time, and the protocol only brings that to 87%. That is the open problem the abstention experiment ([#6](https://github.com/sourav-dhar/MEMo/issues/6)) targets.

### The failures taught more than the successes

- **The first memory scored 2%, and the bug was mine.** I trained LoRA at a learning rate of 2×10⁻⁵ — the paper's rate for *full* fine-tuning. Its LoRA rate is 2×10⁻⁴. A control that asked the memory questions it had been *trained on* caught it: it recalled 8%. ([Write-up](docs/experiments/001-lora-recipe.md).)
- **Fixing the rate was not enough.** At the paper's four epochs, recall of training questions was 12%. The paper trains on 600,000 or more pairs; we have 3,198. Ten epochs reached 78–80% recall.
- **Memorising is not generalising.** The rank-8 model recalled 78% of its training pairs and answered 7% of held-out questions about the same facts — it learned the wordings, not the knowledge. Rank 32 reached 27%, but one seed on 41 questions cannot establish that.
- **More varied data helps — but only if you train on it long enough.** Giving the memory 2.7× more reflections, written with different phrasings, did nothing at matched compute (26% against 23%). At the same ten passes per pair as the baseline it reached 40%, roughly double. No single comparison is significant on 41 questions; the direction held on both seeds. ([Write-up](docs/experiments/002-reflection-diversity.md).)

| run | LoRA rank | epochs | recalls its training questions | held-out accuracy |
|---|---|---|---|---|
| the bug (LR 2e-5) | 32 | 4 | 8% | 2% |
| paper's LoRA recipe | 8 | 4 | 12% | 10% |
| paper's recipe, longer | 8 | 10 | 78% | 7% |
| best of the first recipe | 32 | 10 | 80% | 27% |
| **2.7× more varied data, 10 epochs** | **32** | **10** | **80–90%** | **40%** (46%, 34%) |

### How sure are we

Not very. With 41 questions, any one accuracy carries a 95% interval of roughly ±15 points, so differences smaller than that are reported as *unresolved* and never as findings. Each configuration was trained once. Some of the 15 "unanswerable" questions turned out to have a defensible negative answer in the corpus, and the reference answers are wordier than the questions ask for; both are tracked in [#19](https://github.com/sourav-dhar/MEMo/issues/19). A second model reviewed the two largest pull requests ([#7](https://github.com/sourav-dhar/MEMo/pull/7) and [#18](https://github.com/sourav-dhar/MEMo/pull/18)) and raised 27 issues across three passes; each was fixed and pinned by a test, apart from two minor ones I accepted and documented. It is an automated reviewer, not a human one.

Full tables: [`runs/eval/v3c/results.md`](runs/eval/v3c/results.md) · every answer, verdict and audit row is committed beside it.

## IV · The roadmap

| | Act | Deliverable | |
|---|---|---|---|
| 001 | Scaffolding | repo, design doc, paper digest | done |
| 002 | The artifact | synthesis pipeline, LoRA memory, three-stage protocol, `scripts/chat.py` | done · sample transcripts wait on a human check of the real-person material ([#8](https://github.com/sourav-dhar/MEMo/issues/8)) |
| 003 | The measurements | six systems, blind judge, pre-registered hypotheses | first pass done · more questions and seeds next ([#19](https://github.com/sourav-dhar/MEMo/issues/19)) |
| 004 | The unexplored | reflection diversity ([#20](https://github.com/sourav-dhar/MEMo/issues/20)), abstention ([#6](https://github.com/sourav-dhar/MEMo/issues/6)), corpus-only grouping ([#5](https://github.com/sourav-dhar/MEMo/issues/5)), memory-family matrix ([#4](https://github.com/sourav-dhar/MEMo/issues/4)), temporal staleness ([#3](https://github.com/sourav-dhar/MEMo/issues/3)) | open |
| 005 | The dispatch | write-up of what held and what didn't | — |

**The ledger.** $19.64 of API spend (corpus drafting 1.72 · reflection synthesis 11.45 · independent reviews 3.91 · judges 2.56) and $1.56 of Modal GPU, failed attempts included. Every paid call is cached, written to [`runs/ledger.jsonl`](runs/ledger.jsonl) before use, and stopped by a hard cap.

## V · Run it

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/pytest --cov                    # 200+ offline tests: unit, integration, e2e, regression

# the retrieval baselines need no GPU, but do need keys in a .env: GEN_*/EXEC_* for the
# executive and ANTHROPIC_API_KEY for the judge (the Gemini free tier works as executive)
python scripts/run_eval.py --name mine --systems closed_book bm25_rag gold_docs

# train a memory on Modal and evaluate it (needs a Modal account)
python scripts/build_train.py
modal run scripts/train_modal.py --run-name mine --lora-r 32 --epochs 10
python scripts/run_eval.py --name mine --adapter runs/train/freshcorpus_mine
```

No test touches the network, a GPU or a paid API. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the workflow: issues first, test-first, pull request, green CI, merge commit.

## VI · Field notes

- [MEMO: Memory as a Model](https://arxiv.org/abs/2605.15156) — Quek, Lee, Leong, Verma, et al. NUS, MIT CSAIL, SMART, A*STAR, Liquid AI. The paper itself, kept in [`paper/`](paper/).
- [memo-vs-rag](https://github.com/FareedKhan-dev/memo-vs-rag) — Fareed Khan's $27 reproduction on 200 MuSiQue questions, with hypotheses sealed by hash before the first answer. The standard this study holds itself to.
- [Smriti](https://github.com/arun250492/Smriti) — Arun Kumar Singh's MeMo memory of his own professional profile, trained on a free CPU runner. Proof the method fits in a very small box.

## Colophon

```bibtex
@article{quek2026memo,
  title   = {MEMO: Memory as a Model},
  author  = {Quek, Ryan Wei Heng and Lee, Sanghyuk and Leong, Alfred Wei Lun and Verma, Arun and others},
  journal = {arXiv preprint arXiv:2605.15156},
  year    = {2026}
}
```

<div align="center">
<sub>Written and built by <a href="https://github.com/sourav-dhar">Sourav Dhar</a>, learning in public · MIT licensed<br/>
Figures are SVG, set in Playfair Display (OFL), subset and embedded — no external requests. Fig. 3 is generated from the run's own <code>results.json</code>.</sub>
</div>
