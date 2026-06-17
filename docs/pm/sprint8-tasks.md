# DSPy Integration — Sprint 8: Ensemble + Polish

## Sprint Goal
Ensemble+InferRules working; full test suite; documentation complete.

---

## US-025: Ensemble + InferRules

**T-025.1: Add Ensemble module**
- File: `src/agent/providers/dspy/module_factory.py`
- `"ensemble"` combines multiple module configs, reduces via `majority_vote` or `llm_judge`
- Verify:
  - Unit: Ensemble of 3 mock modules returns majority answer
  - E2E: Ensemble(predict, cot, react) → higher score than any single module

**T-025.2: Add InferRules post-processing**
- File: `src/agent/providers/dspy/module_factory.py`
- `infer_rules = true` → learns routing rules from ensemble outputs
- Verify:
  - Unit: InferRules produces classification rules from 10 examples
  - E2E: Learned rules route correctly on held-out test set

---

## Polish Tasks

**T-POLISH.1: Full integration test suite**
- File: `tests/integration/test_dspy_integration.py`
- 25 test cases (one per user story) that run E2E
- Verify: All 25 pass

**T-POLISH.2: Config validation & error messages**
- Invalid `module` name → clear error
- Missing `signature` when dspy enabled → clear error
- Invalid optimizer name → clear error with list of valid options
- Verify: Unit tests for each validation case

**T-POLISH.3: Documentation**
- File: `docs/dspy-guide.md`
- Config reference for every DSPy option
- Quick-start: "Add DSPy to an existing agent in 3 lines"
- Optimization tutorial: "From baseline to optimized in 5 minutes"

---

## E2E Verification: `scripts/verify_all.py`
```
Full pipeline test:
1. Configure agent with dspy.module = "react"
2. Run evaluate → get baseline score
3. Run optimize (bootstrap) → save compiled
4. Load compiled → run evaluate → verify score improved
5. Switch to ensemble → verify score improved further
6. All 25 features configurable without code changes
```
