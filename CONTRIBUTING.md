# Contributing

## Workflow
1. Open or pick an **issue** (use the templates; experiments state a falsifiable hypothesis first).
2. Branch from `main`: `feat/…`, `fix/…`, `exp/…`, `docs/…`.
3. Write the test first and watch it fail, then the code. Bug fixes get a regression test.
4. Open a **pull request** using the template. CI must pass; conversations must be resolved.
5. Merge with a **merge commit** (keeps each commit visible on `main`).

## Local checks (same as CI)
```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/ruff check src tests scripts && .venv/bin/ruff format --check src tests scripts
.venv/bin/pytest --cov          # unit, integration, e2e, regression; coverage gate 85%
.venv/bin/pytest -m unit        # or one tier at a time
```

## Test tiers
| Tier | Folder | Scope |
|---|---|---|
| unit | `tests/unit` | one function/class, no network |
| integration | `tests/integration` | several real components, fake LLM clients |
| e2e | `tests/e2e` | whole offline flow: corpus → reflections → training file → memory → protocol → transcript |
| regression | `tests/regression` | pinned behaviour: golden transcript, past bugs, corpus invariants |

No test may call a paid API or a GPU. Paid and GPU work is manual, capped, and recorded in `runs/ledger.jsonl`.

## Data rules
FreshCorpus content follows `docs/FRESHCORPUS_RULES.md`. Third-party article text and social
dumps are never committed (`data/freshcorpus/raw/`, `research/`, `review/` are gitignored).

## Reviews
`main` requires passing CI and resolved review conversations. Required human approval is enabled
once a second maintainer exists (GitHub does not allow approving your own PR).
