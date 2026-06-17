# DSPy Integration — Sprint 1: Foundation

## Sprint Goal
DSPy LM wired to platform; basic Predict + Signature working from config.

---

## US-005: dspy.LM Configuration

### Tasks

**T-005.1: Create DSPy LM Adapter**
- File: `src/agent/providers/dspy/lm_adapter.py`
- Create `DSPyLMAdapter` that wraps existing `LLMProvider` → `dspy.LM`
- Read provider/model/options from `Settings.llm`
- Verify:
  - Unit: adapter returns valid `dspy.LM` object
  - E2E: `uv run python -c "from agent.providers.dspy.lm_adapter import get_dspy_lm; lm = get_dspy_lm(); print(lm('hello'))"` returns LLM response

**T-005.2: Add dspy dependency**
- File: `pyproject.toml`
- Add `dspy>=2.6` to dependencies
- Verify: `uv sync && uv run python -c "import dspy; print(dspy.__version__)"`

**T-005.3: Wire dspy.configure() at startup**
- File: `src/agent/runtime/session.py`
- Call `dspy.configure(lm=...)` during `initialize_application` (only if dspy enabled)
- Verify:
  - E2E: `uv run agent --help` still works (no crash when dspy not configured)
  - E2E: With `[dspy] enabled = true` in config, `dspy.settings.lm` returns configured model

---

## US-001: Predict Module

### Tasks

**T-001.1: Create DSPy module factory**
- File: `src/agent/providers/dspy/module_factory.py`
- `ModuleFactory.create(module_type, signature, tools)` → returns `dspy.Module`
- Start with just `"predict"` type
- Verify:
  - Unit: `ModuleFactory.create("predict", "question -> answer")` returns `dspy.Predict`
  - E2E: `uv run python -c "from agent.providers.dspy.module_factory import ModuleFactory; m = ModuleFactory.create('predict', 'question -> answer'); print(m(question='What is 2+2?'))"` returns prediction

**T-001.2: Add `[dspy]` block parsing to AgentConfig**
- File: `src/agent/config.py`
- Add optional `dspy: DspyAgentConfig | None = None` field to `AgentConfig`
- `DspyAgentConfig` has: `module`, `signature`, `adapter`, `enabled`
- Verify:
  - Unit: agents.toml without `[agents.X.dspy]` loads fine (backward compat)
  - Unit: agents.toml with `[agents.X.dspy]` block parses correctly

**T-001.3: Integrate DSPy module into AgentHarness (optional path)**
- File: `src/agent/orchestrator/harness.py`
- If agent has `dspy.enabled = true`, use DSPy module instead of raw LLM call
- Verify:
  - E2E: Agent without dspy block works as before
  - E2E: Agent with `dspy.module = "predict"` answers a question via DSPy

---

## US-002: Signature

### Tasks

**T-002.1: Create SignatureFactory**
- File: `src/agent/providers/dspy/signature_factory.py`
- Parse string format: `"question, context -> answer, confidence"`
- Parse class format from config fields
- Verify:
  - Unit: `SignatureFactory.from_string("question -> answer")` returns valid `dspy.Signature`
  - Unit: Invalid string raises `ValueError` with clear message

---

## US-003: InputField / OutputField

### Tasks

**T-003.1: Support field metadata in config**
- File: `src/agent/providers/dspy/signature_factory.py`
- Parse `[[agents.X.dspy.fields]]` table with `name`, `description`, `type`
- Map to `dspy.InputField(desc=...)` / `dspy.OutputField(desc=...)`
- Verify:
  - Unit: Fields with descriptions produce signature with correct metadata
  - E2E: Agent with field descriptions generates better-constrained outputs

---

## US-004: ChainOfThought

### Tasks

**T-004.1: Add CoT to ModuleFactory**
- File: `src/agent/providers/dspy/module_factory.py`
- Add `"chain_of_thought"` → `dspy.ChainOfThought(signature)`
- Verify:
  - Unit: `ModuleFactory.create("chain_of_thought", "question -> answer")` returns CoT module
  - E2E: `module = "chain_of_thought"` in agent config → output includes `reasoning` field

---

## End-to-End Verification (Sprint 1 Complete)

### Smoke Test Script: `scripts/verify_sprint1.py`
```python
"""Run after Sprint 1 to verify all stories pass."""
import dspy
from agent.providers.dspy.lm_adapter import get_dspy_lm
from agent.providers.dspy.module_factory import ModuleFactory
from agent.providers.dspy.signature_factory import SignatureFactory

# 1. LM adapter works
lm = get_dspy_lm()
assert lm is not None

# 2. Predict works
predict = ModuleFactory.create("predict", "question -> answer")
result = predict(question="What is Python?")
assert result.answer

# 3. ChainOfThought works
cot = ModuleFactory.create("chain_of_thought", "question -> answer")
result = cot(question="Why is the sky blue?")
assert result.answer
assert result.reasoning

# 4. Signature with fields works
sig = SignatureFactory.from_config({
    "signature": "problem, context -> diagnosis, confidence",
    "fields": [
        {"name": "problem", "description": "The issue description"},
        {"name": "diagnosis", "description": "Root cause analysis"},
        {"name": "confidence", "description": "high|medium|low"},
    ]
})
module = ModuleFactory.create("predict", sig)
result = module(problem="DAG failed", context="OOM error in logs")
assert result.diagnosis
assert result.confidence in ("high", "medium", "low")

# 5. Backward compat: agent without dspy still works
from agent.config import Settings, load_agents_config
settings = Settings(_env_file=None, _cli_parse_args=False)
agents = load_agents_config(settings.app.agents_config)
# No crash = pass

print("✅ Sprint 1 verification passed")
```

### Config Example for Testing
```toml
# Add to agents.toml for one test agent:
[agents.researcher.dspy]
enabled = true
module = "chain_of_thought"
signature = "problem, context -> findings, sources, confidence"

[[agents.researcher.dspy.fields]]
name = "problem"
description = "The issue to research"

[[agents.researcher.dspy.fields]]
name = "findings"
description = "Research results with evidence"

[[agents.researcher.dspy.fields]]
name = "confidence"
description = "high|medium|low"
```

---

## Next Sprints (to be detailed after Sprint 1 ships)
- **Sprint 2:** US-006 Tool, US-007 ReAct, US-008 Example, US-015 Adapters
- **Sprint 3:** US-009 Metrics, US-010 Evaluate, US-011 LabeledFewShot, US-016 History
- **Sprint 4:** US-012 Bootstrap, US-013 Refine, US-014 Save/Load
