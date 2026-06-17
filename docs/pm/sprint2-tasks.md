# DSPy Integration — Sprint 2: Tool & Agent Loop + Adapters

## Sprint Goal
ReAct agent with tools working from config; examples loadable; adapters in place.

---

## US-006: Tool Integration

**T-006.1: Create DSPyToolAdapter**
- File: `src/agent/providers/dspy/tool_adapter.py`
- Wrap `ToolRegistry` tools into `dspy.Tool` objects
- Verify:
  - Unit: `DSPyToolAdapter.wrap(fs_read_tool)` returns valid `dspy.Tool`
  - E2E: DSPy module with tool calls `fs_read` and gets file content

**T-006.2: Auto-resolve tools from agent config**
- File: `src/agent/providers/dspy/module_factory.py`
- `ModuleFactory.create("react", sig, tools=["search_web", "fs_read"])` resolves from registry
- Verify:
  - Unit: passing tool names resolves to DSPy Tool list
  - E2E: Agent config `tools = ["fs_read"]` → DSPy module can read files

---

## US-007: ReAct Agent

**T-007.1: Add ReAct to ModuleFactory**
- File: `src/agent/providers/dspy/module_factory.py`
- `"react"` → `dspy.ReAct(signature, tools=tools, max_iters=N)`
- Verify:
  - Unit: factory creates ReAct with correct tool count
  - E2E: `module = "react"` agent answers question using tool calls (observe traces in log)

**T-007.2: Capture ReAct traces in execution metadata**
- File: `src/agent/providers/dspy/module_factory.py`
- Store thought/action/observation steps in result metadata
- Verify:
  - E2E: After ReAct run, trace contains at least 1 thought + 1 action

---

## US-008: Example / Few-Shot Data

**T-008.1: Create ExampleLoader**
- File: `src/agent/providers/dspy/example_loader.py`
- Load JSONL → `list[dspy.Example]`; handle missing file gracefully
- Verify:
  - Unit: 3-line JSONL → 3 `dspy.Example` objects with correct fields
  - Unit: missing file → empty list + warning log

---

## US-015: Adapters

**T-015.1: Create AdapterFactory**
- File: `src/agent/providers/dspy/adapter_factory.py`
- Map `"chat"` → `dspy.ChatAdapter`, `"json"` → `dspy.JSONAdapter`
- Verify:
  - Unit: `AdapterFactory.create("json")` returns JSONAdapter
  - Unit: invalid name raises ValueError

---

## E2E Verification: `scripts/verify_sprint2.py`
```
1. ReAct agent calls fs_read tool to answer "What's in README.md?"
2. ExampleLoader loads 3 examples from test JSONL
3. JSON adapter produces structured output
```
