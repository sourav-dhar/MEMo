## What & why
<!-- One paragraph: the change and the reason. Link the issue: "Closes #N". -->

## How it works
<!-- Design in a few bullets. Call out anything non-obvious or any deviation from the plan/spec. -->

## Evidence
- [ ] `pytest` green locally (unit · integration · e2e · regression)
- [ ] `ruff check` and `ruff format --check` clean
- [ ] New behaviour has a test that **failed first** (RED -> GREEN)
- [ ] Bugs fixed here have a regression test naming the bug

## Experiments / spend (if any)
<!-- Model, dataset, seeds, cost from runs/ledger.jsonl, where results are committed. -->

## Risk & rollback
<!-- What could break? Data-affecting changes (corpus, eval sets, prompts) need extra care. -->

## Data & safety checklist
- [ ] No secrets, tokens or third-party article text committed
- [ ] Claims about real people are attributed (see docs/FRESHCORPUS_RULES.md)
- [ ] Eval questions are not in any training set (`tests/regression` enforces this)
