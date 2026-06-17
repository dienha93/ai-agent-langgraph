# DSPy Integration — Sprint 5: Advanced Optimizers I

## Sprint Goal
GEPA and MIPROv2 runnable via CLI; KNN dynamic example selection working.

---

## US-017: GEPA Optimizer

**T-017.1: Add GEPA optimizer**
- File: `src/agent/providers/dspy/optimizer_factory.py`
- Config: `num_candidates`, `num_threads`, `auto = "light"|"medium"|"heavy"`
- Verify:
  - Unit: GEPA config parses correctly
  - E2E: `uv run agent dspy optimize --optimizer gepa --module researcher` runs 2+ iterations, saves best

---

## US-018: MIPROv2 Optimizer

**T-018.1: Add MIPROv2 optimizer**
- File: `src/agent/providers/dspy/optimizer_factory.py`
- Config: `num_trials`, `auto`, `valset_path`
- Verify:
  - Unit: MIPROv2 constructs with correct params
  - E2E: Optimize with MIPROv2 → score > BootstrapFewShot score

---

## US-019: KNNFewShot

**T-019.1: Add KNNFewShot optimizer**
- File: `src/agent/providers/dspy/optimizer_factory.py`
- Config: `k`, `embedding_model`
- Build vector index at compile time, cache to disk
- Verify:
  - Unit: KNN retrieves nearest example from 5-example set
  - E2E: At runtime, different inputs get different few-shot examples

---

## E2E Verification: `scripts/verify_sprint5.py`
```
1. GEPA optimize → score improvement logged
2. MIPROv2 optimize → score > GEPA on same dataset
3. KNN selects different examples for different inputs (print selected demos)
```
