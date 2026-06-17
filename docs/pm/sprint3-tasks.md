# DSPy Integration — Sprint 3: Metrics + Evaluate + History

## Sprint Goal
Evaluate command working; first optimizer (LabeledFewShot) compiling; history wired.

---

## US-009: Metrics

**T-009.1: Create MetricFactory**
- File: `src/agent/providers/dspy/metric_factory.py`
- Built-in: `exact_match`, `semantic_f1`, `llm_judge`
- Custom: load from Python module path `"mymodule.my_fn"`
- Verify:
  - Unit: `exact_match(example, pred)` returns 1.0 when match, 0.0 otherwise
  - Unit: custom metric loaded from dotted path works

---

## US-010: Evaluate CLI

**T-010.1: Add `agent dspy evaluate` CLI command**
- File: `src/agent/cli.py` + `src/agent/providers/dspy/evaluate.py`
- `uv run agent dspy evaluate --module researcher --dataset data/eval.jsonl`
- Output JSON: `{score, num_examples, pass_rate}`
- Verify:
  - E2E: Run evaluate on 5-example JSONL → prints score and saves result JSON
  - E2E: `--threads 4` flag works without error

---

## US-011: LabeledFewShot

**T-011.1: Add LabeledFewShot optimizer**
- File: `src/agent/providers/dspy/optimizer_factory.py`
- `OptimizerFactory.create("labeled_few_shot", k=3)` → returns configured optimizer
- Verify:
  - Unit: optimizer compiles module with k=3 demos
  - E2E: `uv run agent dspy optimize --module researcher --optimizer labeled_few_shot` produces compiled file

---

## US-016: History / Conversation Context

**T-016.1: Pass conversation history to DSPy modules**
- File: `src/agent/providers/dspy/module_factory.py`
- When `history_enabled = true`, inject last N messages as `dspy.History`
- Verify:
  - Unit: module receives history when enabled, empty when disabled
  - E2E: Multi-turn conversation → second query references first answer

---

## E2E Verification: `scripts/verify_sprint3.py`
```
1. Evaluate researcher on 5 examples → score > 0
2. LabeledFewShot compiles and saves to disk
3. History-enabled agent answers follow-up question correctly
```
