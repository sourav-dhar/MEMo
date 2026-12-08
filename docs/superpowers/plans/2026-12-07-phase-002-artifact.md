# Phase 002 — The Artifact: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A complete end-to-end MeMo run at demo scale — the 5-step synthesis pipeline distills FreshCorpus into reflections, a Qwen2.5-1.5B-Instruct memory is LoRA-trained on Modal, and an interactive CLI shows a frozen executive interrogating the memory through the paper's 3-stage protocol.

**Architecture:** `src/memo/` package with four subsystems: `clients` (OpenAI-compatible + fake, disk cache, cost ledger), `synth` (the 5 steps as pure functions over a client), `memory` (training-set builder + Modal LoRA trainer + local inference), `executive` (3-stage protocol state machine). All LLM-touching code is offline-testable through `FakeClient`. Every paid call is cached and ledgered with hard budget stops.

**Tech Stack:** Python 3.12, uv + pyproject (src layout), pytest, Modal (training GPU), transformers+peft+trl (LoRA SFT), any OpenAI-compatible chat API for generator/executive, local transformers (MPS/CPU) for memory inference at demo time.

**Spec:** `docs/DESIGN.md` (goals, locked decisions) + paper reference `paper/2605.15156v2.pdf` (Alg. 1, §4.4, App. F/J).

## Global Constraints

- Python 3.12; package name `memo`; src layout already present.
- No test may hit the network or spend money: all LLM tests use `FakeClient`; tokenizer-dependent tests use a stub tokenizer.
- Budget caps (USD, hard stop): `SYNTH_CAP=8.0`, `TRAIN_CAP=10.0`, `EVAL_CAP=5.0` for this phase. Every paid call appends to `runs/ledger.jsonl` *before* the response is used.
- Protocol constants from the paper: stage budgets 1/7/8; temperatures — stage 1 exec 0.4 / mem 0.1, stage 2 exec 0.4 / mem 0.1, stage 3 exec 1.0 / mem 0.3, final synthesis exec 0.3.
- Training: LoRA r=32, alpha=64, dropout 0.05, targets `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`; LR 2e-5, constant-with-warmup (ratio 0.05), weight decay 0.01, max-grad-norm 1.0, BF16, loss on answer tokens only.
- No document identifiers or watermarks in generated QA text (paper §4.1).

## Review Focus

1. **Malformed generator JSON** — every synth parser must salvage or skip a bad item, never crash the pipeline; pin with malformed-fixture tests in Task 4.
2. **Answer-mask off-by-one** — training on question tokens silently ruins the memory; pin with exact token-boundary assertions in Task 7.
3. **Budget overrun via retry loops** — a retrying call must re-check the cap each attempt; pin with a ledger test in Task 1.
4. **Memory says nothing / refuses** — empty or "I don't know" memory answers must advance the protocol (streak tracker), not crash or loop; pin in Task 9.
5. **Cache collisions** — identical prompt at different model/temperature must miss; pin cache-key test in Task 2.

---

### Task 1: Config + cost ledger

**Files:**
- Create: `src/memo/config.py`, `src/memo/ledger.py`, `pyproject.toml`
- Test: `tests/test_ledger.py`

**Interfaces:**
- Produces: `Config` dataclass (env-driven: `GEN_BASE_URL`, `GEN_API_KEY`, `GEN_MODEL`, `EXEC_*` same trio, caps); `Ledger.record(kind: str, model: str, usd: float, meta: dict) -> None`; `Ledger.spent(kind: str) -> float`; `Ledger.check(kind: str, cap: float) -> None` raising `BudgetExceeded`.

- [ ] Write failing tests: `test_record_appends_jsonl`, `test_spent_sums_by_kind`, `test_check_raises_over_cap`, `test_check_rechecked_each_call` (two records then check raises)
- [ ] Run: `pytest tests/test_ledger.py -v` — expect FAIL (module missing)
- [ ] Implement `pyproject.toml` (deps: `openai`, `pydantic`; dev: `pytest`), `config.py`, `ledger.py` (JSONL at `runs/ledger.jsonl`, path injectable)
- [ ] Run tests — expect PASS
- [ ] Commit: `feat: config, cost ledger with hard budget stops`

### Task 2: LLM client layer

**Files:**
- Create: `src/memo/clients.py`
- Test: `tests/test_clients.py`

**Interfaces:**
- Produces: `Chat` protocol with `complete(messages: list[dict], temperature: float, max_tokens: int = 1024) -> str`; `OpenAICompatClient(cfg, ledger, cache_path, kind)` implementing it with sqlite cache keyed on `(model, temperature, messages_hash)` and per-call ledger append (price table per model in `config.py`); `FakeClient(responses: list[str] | dict[str, str])` for tests.

- [ ] Write failing tests: `test_fake_client_returns_scripted`, `test_cache_hit_skips_api_and_ledger`, `test_cache_key_varies_with_temperature_and_model`, `test_call_appends_ledger_before_return`
- [ ] Run — expect FAIL
- [ ] Implement; the OpenAI SDK call lives behind one private method so tests monkeypatch it
- [ ] Run — expect PASS
- [ ] Commit: `feat: cached, ledgered OpenAI-compatible client + offline fake`

### Task 3: Corpus model, chunking, groups

**Files:**
- Create: `src/memo/corpus.py`
- Test: `tests/test_corpus.py`

**Interfaces:**
- Produces: `Doc(id: str, title: str, text: str, topics: list[str])`; `load_corpus(dir: Path) -> list[Doc]` (markdown files, YAML front-matter `title:`/`topics:`); `chunk(doc: Doc, max_chars: int = 6000) -> list[str]` (paragraph-boundary splits); `topic_groups(docs: list[Doc]) -> dict[str, list[str]]` (topic → doc ids; this is the *honest, corpus-only* grouping — no question access).

- [ ] Write failing tests: `test_load_corpus_parses_frontmatter`, `test_chunk_respects_paragraphs`, `test_chunk_under_limit`, `test_topic_groups_from_frontmatter_only`
- [ ] Run — FAIL; implement; run — PASS
- [ ] Commit: `feat: corpus loading, chunking, corpus-only topic groups`

### Task 4: Synthesis steps 1–2 (extraction, consolidation)

**Files:**
- Create: `src/memo/synth/__init__.py`, `src/memo/synth/schemas.py`, `src/memo/synth/prompts.py`, `src/memo/synth/steps.py`
- Test: `tests/test_synth_steps.py`

**Interfaces:**
- Produces: `QAPair(question: str, answer: str, kind: Literal["direct","indirect","merged","entity","cross"])`; `step1_extract(client: Chat, chunk: str) -> list[QAPair]` (one call, JSON array of `{question, answer, kind}` with kind direct|indirect); `step2_consolidate(client: Chat, pairs: list[QAPair]) -> list[QAPair]` (returns merged pairs only; caller unions). Parser `parse_qa_json(text: str, allowed_kinds: set[str]) -> list[QAPair]` tolerates code fences, skips malformed items, returns `[]` on unparseable text.

- [ ] Write failing tests: `test_step1_parses_direct_and_indirect`, `test_parse_skips_malformed_items`, `test_parse_unparseable_returns_empty`, `test_step2_returns_merged_kind`
- [ ] Run — FAIL; implement (prompts as module constants, instructing self-contained JSON output, no doc identifiers); run — PASS
- [ ] Commit: `feat: synthesis steps 1-2 — fact extraction and consolidation`

### Task 5: Synthesis steps 3–4 (verification, entity surfacing)

**Files:**
- Modify: `src/memo/synth/steps.py`, `src/memo/synth/prompts.py`
- Test: `tests/test_synth_steps.py`

**Interfaces:**
- Produces: `step3_verify(client, pairs, chunk) -> list[QAPair]` (generator labels each pair `keep` / `rewrite:<new q>` / `drop`; rewritten questions replace originals); `step4_entities(client, pairs) -> list[QAPair]` (kind `entity`: attributes in question, identity in answer).

- [ ] Write failing tests: `test_step3_drops_and_rewrites`, `test_step4_entity_pairs_answer_names_entity`
- [ ] Run — FAIL; implement; run — PASS
- [ ] Commit: `feat: synthesis steps 3-4 — verification and entity surfacing`

### Task 6: Step 5 + pipeline runner

**Files:**
- Modify: `src/memo/synth/steps.py`, `src/memo/synth/prompts.py`
- Create: `src/memo/synth/pipeline.py`, `scripts/synthesize.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces: `step5_cross(client, group_pairs: list[QAPair]) -> list[QAPair]` (converging clues + parallel properties, kind `cross`); `run_pipeline(client, docs, groups, out_dir: Path) -> PipelineStats` writing `step{1..5}.jsonl` + `pairs.jsonl` + `stats.json`, resumable (skips chunks already in step files); CLI `python scripts/synthesize.py --corpus data/freshcorpus --out runs/synth/freshcorpus`.

- [ ] Write failing tests: `test_step5_cross_pairs`, `test_pipeline_writes_all_artifacts`, `test_pipeline_resumes_skipping_done_chunks` (FakeClient counts calls)
- [ ] Run — FAIL; implement; run — PASS
- [ ] Commit: `feat: cross-document synthesis and resumable pipeline runner`

### Task 7: Training-set builder with answer-only masking

**Files:**
- Create: `src/memo/memory/__init__.py`, `src/memo/memory/data.py`
- Test: `tests/test_memory_data.py`

**Interfaces:**
- Produces: `build_training_file(pairs_path: Path, out_path: Path, eval_questions: list[str]) -> int` (chat-format JSONL `{"messages":[{"role":"user",...},{"role":"assistant",...}]}`, dedupes exact questions, excludes any question whose normalized form appears in `eval_questions`); `mask_labels(input_ids: list[int], assistant_start: int) -> list[int]` (−100 before `assistant_start`).

- [ ] Write failing tests: `test_dedupe_and_eval_exclusion`, `test_mask_boundary_exact` (stub tokenizer; assert label −100 run ends exactly at assistant start index), `test_chat_jsonl_shape`
- [ ] Run — FAIL; implement; run — PASS
- [ ] Commit: `feat: training-set builder, answer-token-only masking`

### Task 8: Modal LoRA trainer

**Files:**
- Create: `scripts/train_modal.py` (a Modal app; not imported by tests)

**Interfaces:**
- Consumes: training JSONL from Task 7.
- Produces: Modal function `train(base_model: str, train_file: str, epochs: int = 4, lora_r: int = 32) -> None` on one L4/A10G, using trl `SFTTrainer` with completion-only loss (Global Constraints hyperparameters), writing adapter + `loss_log.json` to a Modal volume and pulling them to `runs/train/<run-name>/`; `modal run scripts/train_modal.py --train-file runs/train/freshcorpus.jsonl --base Qwen/Qwen2.5-1.5B-Instruct`.

- [ ] Implement the Modal app (image: `transformers`, `peft`, `trl`, `torch`; volume `memo-models`)
- [ ] Smoke-verify locally: `modal run scripts/train_modal.py --smoke` trains 10 steps on 32 pairs with `Qwen/Qwen2.5-1.5B-Instruct`; expected: loss decreases, adapter files land in `runs/train/smoke/`, cost logged to ledger (GPU seconds × rate)
- [ ] Commit: `feat: Modal LoRA trainer for the memory model`

### Task 9: Memory inference + executive protocol

**Files:**
- Create: `src/memo/memory/infer.py`, `src/memo/executive/__init__.py`, `src/memo/executive/prompts.py`, `src/memo/executive/protocol.py`
- Test: `tests/test_protocol.py`

**Interfaces:**
- Consumes: `Chat` protocol (the memory is exposed as a `Chat` too — `LocalMemory(adapter_dir: Path)` on MPS/CPU).
- Produces: `run_protocol(executive: Chat, memory: Chat, question: str, budgets=(1,7,8)) -> Transcript` where `Transcript.answer: str` and `Transcript.turns: list[Turn(stage, speaker, text)]`; helpers `StreakTracker.update(entity: str, answered: bool)`, `best_candidate(ranked: list[str]) -> str`, entity pivot mid-stage-3.

- [ ] Write failing tests (Fake exec + fake memory, scripted): `test_stage1_decomposes_and_grounds`, `test_stage2_pins_entity_within_budget`, `test_stage2_no_candidates_skips_to_synthesis`, `test_unanswered_streak_demotes_candidate`, `test_stage3_pivot_overwrites_entity`, `test_empty_memory_answer_advances_not_crashes`, `test_budgets_respected`
- [ ] Run — FAIL; implement (stage prompts as constants; executive emits JSON control lines the state machine parses, with tolerant fallback); run — PASS
- [ ] Commit: `feat: 3-stage executive protocol with streak tracker and entity pivot`

### Task 10: FreshCorpus content

**Files:**
- Create: `data/freshcorpus/*.md` (~40 docs), `data/freshcorpus/eval.json`, `data/freshcorpus/unanswerable.json`

**Interfaces:**
- Produces: docs with `title:`/`topics:` front-matter, deliberately cross-referencing entities across docs; `eval.json`: ~30 `{question, answer, hops}` held-out questions; `unanswerable.json`: ~15 questions about corpus entities with no answer in the corpus.

- [ ] Research and write the docs (post-cutoff AI events, last ~60 days; every fact sourced from a public page; 2+ topics shared across ≥3 docs each)
- [ ] Write eval + unanswerable sets; verify no eval question text appears verbatim in any doc; verify each eval answer is derivable from the docs alone
- [ ] Verification: `pytest tests/test_corpus.py -v` still passes against the real corpus dir (add `test_freshcorpus_loads_and_groups`)
- [ ] Commit: `data: FreshCorpus — post-cutoff corpus, eval and unanswerable sets`

### Task 11: Demo CLI + end-to-end run

**Files:**
- Create: `scripts/chat.py`, `runs/demo/README.md` (results note)
- Test: `tests/test_chat_render.py`

**Interfaces:**
- Consumes: `run_protocol`, `LocalMemory`, `OpenAICompatClient`.
- Produces: `python scripts/chat.py "question"` — renders the interrogation live (stage headers, exec questions, memory answers, final answer); `--transcript out.md` saves it; interactive mode with no args.

- [ ] Write failing test: `test_transcript_renders_stages_and_answer` (render function, fake transcript)
- [ ] Run — FAIL; implement renderer + CLI; run — PASS
- [ ] Execute the phase end-to-end: synthesize FreshCorpus → build training file → Modal-train Qwen2.5-1.5B-Instruct (4 epochs) → chat demo answers 5 scripted questions; record spend from ledger in `runs/demo/README.md` with 3 sample transcripts
- [ ] Commit: `feat: demo CLI; results: first end-to-end artifact run`

---

## Self-review notes

- Spec coverage: all five synthesis steps (Tasks 4–6), answer-only training (7–8), full protocol with helpers (9), demo corpus + unanswerable set for the abstention work later (10), artifact (11). Honest grouping enters at Task 3 (`topic_groups` takes no questions). Abstention *training* and benchmarks are Phase 003/004, not here.
- Review Focus items are pinned: 1→Task 4 tests, 2→Task 7, 3→Task 1, 4→Task 9, 5→Task 2.
- Types consistent: `Chat` protocol consumed by synth, protocol, and memory alike; `QAPair.kind` closed set.
