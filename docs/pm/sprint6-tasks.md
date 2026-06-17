# DSPy Integration — Sprint 6: Quality Strategies + MCP

## Sprint Goal
BestOfN and Parallel working; MCP tools available to DSPy modules.

---

## US-020: BestOfN

**T-020.1: Add BestOfN module wrapper**
- File: `src/agent/providers/dspy/module_factory.py`
- `"best_of_n"` wraps module, samples N outputs, returns highest-scoring
- Verify:
  - Unit: BestOfN with N=3 returns best of 3 mocked outputs
  - E2E: BestOfN produces higher metric score than single-shot (measure on 10 examples)

---

## US-021: Parallel Execution

**T-021.1: Add Parallel module**
- File: `src/agent/providers/dspy/module_factory.py`
- `parallel = true` → `dspy.Parallel` wraps independent sub-tasks
- Verify:
  - Unit: 3 parallel calls complete and return ordered results
  - E2E: Wall-clock time with parallel < sequential (measure with timer)

---

## US-024: MCP Integration

**T-024.1: Create MCPToolAdapter for DSPy**
- File: `src/agent/providers/dspy/mcp_adapter.py`
- Convert MCP server tools → `dspy.Tool` objects
- Verify:
  - Unit: Mock MCP server exposes 2 tools → adapter produces 2 `dspy.Tool`
  - E2E: DSPy ReAct agent uses MCP tool to answer question

---

## E2E Verification: `scripts/verify_sprint6.py`
```
1. BestOfN(n=3) scores higher than single Predict on 5 examples
2. Parallel(3 tasks) completes faster than sequential
3. MCP tool callable from DSPy module
```
