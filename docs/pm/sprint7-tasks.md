# DSPy Integration — Sprint 7: Finetune + BetterTogether

## Sprint Goal
Finetune pipeline end-to-end; BetterTogether alternating rounds.

---

## US-022: BootstrapFinetune

**T-022.1: Add BootstrapFinetune optimizer**
- File: `src/agent/providers/dspy/optimizer_factory.py`
- Config: `target_model`, `finetune_provider`, `max_cost_usd`
- Export training data → trigger finetune job → poll status
- Verify:
  - Unit: Config validation catches missing target_model
  - E2E (mock mode): Export training JSONL + simulate finetune completion → load finetuned model

**T-022.2: Add cost guard**
- Abort if estimated cost > `max_cost_usd`
- Verify: Unit: cost exceeds limit → raises error before API call

---

## US-023: BetterTogether

**T-023.1: Add BetterTogether optimizer**
- File: `src/agent/providers/dspy/optimizer_factory.py`
- Alternates prompt optimization + finetune for N rounds
- Config: `rounds`, requires both prompt optimizer + finetune config
- Verify:
  - Unit: Validates both sub-configs present
  - E2E (mock): 2 rounds alternating → final score logged per round

---

## E2E Verification: `scripts/verify_sprint7.py`
```
1. BootstrapFinetune exports valid training JSONL (check format)
2. Cost guard blocks when limit exceeded
3. BetterTogether logs per-round scores (mock mode)
```
