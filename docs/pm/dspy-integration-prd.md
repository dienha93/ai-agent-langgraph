# PRD: DSPy Integration into AI Agent Platform
> Created: 2026-06-06 | Status: Draft | Owner: PM

## 1. EPIC OVERVIEW

| Epic | Title | Features | Sprint |
|------|-------|----------|--------|
| E1 | DSPy Foundation | Predict, Signature, InputField/OutputField, ChainOfThought, dspy.LM | S1–S2 |
| E2 | Tool & Agent Loop | Tool, ReAct, Example | S2–S3 |
| E3 | Optimization Basics | Metrics, Evaluate, LabeledFewShot, BootstrapFewShot | S3–S4 |
| E4 | Production Hardening | Refine, Save/Load, Adapters, History | S4–S5 |
| E5 | Advanced Optimizers | GEPA, MIPROv2, KNNFewShot, BestOfN, Parallel | S5–S7 |
| E6 | Expert / Finetune | BootstrapFinetune, BetterTogether, MCP Integration, Ensemble+InferRules | S7–S9 |

---

## 2. USER STORIES

### EPIC 1 — DSPy Foundation

---

## US-001: Predict Module
- **As a** developer
- **I want** to declare a `dspy.Predict` step in an agent's config
- **So that** the agent can call an LLM with a typed signature without writing prompt strings
- **Acceptance Criteria**:
  1. `[dspy.predict]` block accepted in `agents.toml`
  2. `DSPyPredictProvider` implements `DSPyModuleProvider` ABC
  3. Module registered in `ComponentRegistry` under key `"dspy_predict"`
  4. Existing non-DSPy agents unaffected (backward compatible)
  5. Unit test: predict returns structured output matching declared output fields
- **Dependencies**: None (first story)
- **Estimated effort**: M

---

## US-002: Signature
- **As a** developer
- **I want** to define typed input/output signatures in TOML config
- **So that** I can declare what data flows in and out of a DSPy module without Python code
- **Acceptance Criteria**:
  1. `signature` key in `[dspy.*]` blocks accepts string format `"field1, field2 -> output1"`
  2. `SignatureFactory` parses config strings into `dspy.Signature` objects
  3. Signature validation errors surface as config load errors (fail-fast)
  4. Invalid signatures produce a descriptive error message with the offending config key
  5. Unit test: valid and invalid signature strings
- **Dependencies**: US-001
- **Estimated effort**: S

---

## US-003: InputField / OutputField
- **As a** developer
- **I want** to annotate fields with descriptions and types in config
- **So that** DSPy modules have rich field metadata for better prompting
- **Acceptance Criteria**:
  1. `[[dspy.fields]]` table-array accepted with `name`, `type`, `description`, `prefix` keys
  2. Fields mapped to `dspy.InputField` or `dspy.OutputField` based on position in signature
  3. Field descriptions included in generated prompts
  4. Unit test: field metadata round-trips through config → DSPy object
- **Dependencies**: US-002
- **Estimated effort**: S

---

## US-004: ChainOfThought
- **As a** developer
- **I want** to enable chain-of-thought reasoning via config flag
- **So that** agents reason step-by-step without manual prompt engineering
- **Acceptance Criteria**:
  1. `module = "chain_of_thought"` in `[dspy.*]` block selects `dspy.ChainOfThought`
  2. `DSPyChainOfThoughtProvider` wraps signature with CoT reasoning field
  3. Intermediate reasoning trace available in agent output metadata
  4. Config toggle: `cot_enabled = true/false`
  5. Unit test: output contains `reasoning` field when CoT enabled
- **Dependencies**: US-002, US-003
- **Estimated effort**: M

---

## US-005: dspy.LM Configuration
- **As a** platform operator
- **I want** to configure DSPy's LM backend via `config.toml`
- **So that** DSPy uses the same model provider already configured for the rest of the platform
- **Acceptance Criteria**:
  1. `[components] dspy_lm = "openai"` key added to `config.toml`
  2. `DSPyLMAdapter` bridges existing `LLMProvider` interface to `dspy.LM`
  3. `dspy.configure(lm=...)` called during platform init using the adapter
  4. Supports all existing LLM providers: openai, anthropic, ollama, bedrock
  5. Unit test: DSPy LM adapter returns expected model string per provider
- **Dependencies**: US-001
- **Estimated effort**: M

---

## US-006: Tool Integration
- **As a** developer
- **I want** to register existing platform tools as DSPy tools
- **So that** DSPy modules can call the same tools already used by LangGraph agents
- **Acceptance Criteria**:
  1. `tools = ["search_web", "fs_read"]` in `[dspy.*]` config block
  2. `DSPyToolAdapter` wraps `SearchProvider` and other tools into `dspy.Tool`
  3. Tool list resolved from `ComponentRegistry` at runtime
  4. Tools callable from within DSPy modules via `dspy.Tool` protocol
  5. Unit test: tool adapter wraps mock tool and returns valid DSPy Tool object
- **Dependencies**: US-001, US-005
- **Estimated effort**: M

---

## US-007: ReAct Agent
- **As a** developer
- **I want** to configure a ReAct-style agent using DSPy via TOML
- **So that** I get reasoning + tool-use loops without LangGraph boilerplate
- **Acceptance Criteria**:
  1. `module = "react"` in agent config selects `dspy.ReAct`
  2. `DSPyReActProvider` wires signature + tools into `dspy.ReAct`
  3. Max iterations configurable: `max_iters = 5`
  4. Agent traces (thought/action/observation) captured in execution metadata
  5. Unit test: ReAct agent produces final answer after ≥1 tool call on a mock task
- **Dependencies**: US-004, US-006
- **Estimated effort**: L

---

## US-008: Example / Few-Shot Data
- **As a** developer
- **I want** to define `dspy.Example` objects in config or JSONL files
- **So that** modules have ground-truth examples available for optimization and testing
- **Acceptance Criteria**:
  1. `examples_path = "data/examples.jsonl"` in `[dspy.*]` block
  2. `ExampleLoader` reads JSONL, converts rows to `dspy.Example` objects
  3. Examples accessible via `ComponentRegistry.get_examples(module_name)`
  4. Empty/missing file handled gracefully (returns empty list, logs warning)
  5. Unit test: loader parses JSONL with 3 examples and returns correct `dspy.Example` list
- **Dependencies**: US-001
- **Estimated effort**: S

---

### EPIC 3 — Optimization Basics

---

## US-009: Metrics
- **As a** ML engineer
- **I want** to define evaluation metrics in config
- **So that** DSPy optimizers know what to maximize
- **Acceptance Criteria**:
  1. `metric = "exact_match"` or `metric = "llm_judge"` in `[dspy.optimize]` block
  2. `MetricFactory` maps string keys to callable metric functions
  3. Custom metric loadable from a Python module path: `metric = "mymodule.my_metric"`
  4. Metric receives `(example, prediction, trace)` and returns float
  5. Unit test: built-in `exact_match` returns 1.0 for matching outputs, 0.0 otherwise
- **Dependencies**: US-008
- **Estimated effort**: M

---

## US-010: Evaluate
- **As a** ML engineer
- **I want** to run `dspy.Evaluate` against a dataset via CLI command
- **So that** I can measure module performance before and after optimization
- **Acceptance Criteria**:
  1. CLI: `agent dspy evaluate --module <name> --dataset <path>` command
  2. Results output as JSON: `{score, num_examples, pass_rate, per_example}`
  3. Results saved to `./docs/metrics/<module>-eval-<timestamp>.json`
  4. Parallel evaluation supported: `--threads 4`
  5. Unit test: evaluate on 5-example mock dataset returns correct aggregate score
- **Dependencies**: US-009
- **Estimated effort**: M

---

## US-011: LabeledFewShot
- **As a** ML engineer
- **I want** to apply `LabeledFewShot` optimizer with labeled examples from config
- **So that** modules get few-shot prompts compiled from curated data
- **Acceptance Criteria**:
  1. `optimizer = "labeled_few_shot"` in `[dspy.optimize]` selects this optimizer
  2. `k` parameter configurable: `k = 3`
  3. Compiled module saved to path in `[dspy.optimize] save_path`
  4. Optimization runs without modifying source agent config (immutable config principle)
  5. Unit test: compiled program has `k` examples in its demos
- **Dependencies**: US-008, US-009
- **Estimated effort**: M

---

## US-012: BootstrapFewShot
- **As a** ML engineer
- **I want** to run `BootstrapFewShot` to auto-generate few-shot examples
- **So that** I can improve module quality without manually labeling examples
- **Acceptance Criteria**:
  1. `optimizer = "bootstrap_few_shot"` selects this optimizer
  2. `max_bootstrapped_demos` and `max_labeled_demos` configurable in TOML
  3. Trainset path configurable: `trainset_path = "data/train.jsonl"`
  4. Bootstrap traces logged with score per example
  5. Unit test: optimizer runs on 10-example mock trainset without error
- **Dependencies**: US-011
- **Estimated effort**: L

---

### EPIC 4 — Production Hardening

---

## US-013: Refine
- **As a** developer
- **I want** to use `dspy.Refine` to iteratively improve outputs
- **So that** low-quality outputs are automatically retried with corrective feedback
- **Acceptance Criteria**:
  1. `module = "refine"` wraps any existing DSPy module with refinement loop
  2. `N` (refinement iterations) configurable: `refine_n = 3`
  3. Reward function configurable (reuses metric from US-009)
  4. Final output is the highest-scoring of N attempts
  5. Unit test: Refine selects the best output among N mocked attempts
- **Dependencies**: US-007, US-009
- **Estimated effort**: M

---

## US-014: Save / Load Compiled Programs
- **As a** platform operator
- **I want** to save and load compiled DSPy programs to/from disk
- **So that** optimized programs persist across restarts without re-running optimization
- **Acceptance Criteria**:
  1. `save_path = "models/dspy/<module>.json"` in agent config
  2. Platform auto-loads compiled program at startup if file exists
  3. Falls back to uncompiled module if file missing (logs info message)
  4. CLI: `agent dspy save --module <name>` and `agent dspy load --module <name>`
  5. Unit test: save → load round-trip produces identical program structure
- **Dependencies**: US-011
- **Estimated effort**: M

---

## US-015: Adapters (Chat/JSON/Text)
- **As a** developer
- **I want** to select output adapter format via config
- **So that** DSPy modules can output structured JSON or plain text depending on agent needs
- **Acceptance Criteria**:
  1. `adapter = "chat"` | `"json"` | `"text"` in `[dspy.*]` config
  2. `AdapterFactory` maps strings to `dspy.ChatAdapter`, `dspy.JSONAdapter`, etc.
  3. JSON adapter validates output against declared output fields
  4. Invalid adapter name raises config load error
  5. Unit test: JSON adapter parses structured output into Python dict
- **Dependencies**: US-003
- **Estimated effort**: S

---

## US-016: History / Conversation Context
- **As a** developer
- **I want** DSPy modules to access conversation history
- **So that** multi-turn agents maintain context across calls
- **Acceptance Criteria**:
  1. `history_enabled = true` in agent config passes session history to DSPy modules
  2. History sourced from existing `MemoryProvider` (US-005 bridge)
  3. History window configurable: `history_window = 10` (last N turns)
  4. History formatted per active adapter (chat/JSON/text)
  5. Unit test: module receives last N messages from mock memory store
- **Dependencies**: US-005, US-015
- **Estimated effort**: M

---

### EPIC 5 — Advanced Optimizers

---

## US-017: GRPO / GEPA Optimizer
- **As a** ML engineer
- **I want** to run the GEPA (Gradient-free Evolutionary Prompt Assembler) optimizer
- **So that** I can find high-quality prompt instructions without gradient access
- **Acceptance Criteria**:
  1. `optimizer = "gepa"` in `[dspy.optimize]` selects this optimizer
  2. `num_candidates` and `num_threads` configurable
  3. Optimization progress logged per iteration (score, best candidate)
  4. Best program auto-saved on completion
  5. Unit test: GEPA runs for 2 iterations on mock module without error
- **Dependencies**: US-012
- **Estimated effort**: L

---

## US-018: MIPROv2 Optimizer
- **As a** ML engineer
- **I want** to run MIPROv2 for instruction + few-shot joint optimization
- **So that** I get state-of-the-art prompt performance with minimal labeled data
- **Acceptance Criteria**:
  1. `optimizer = "mipro_v2"` selects this optimizer
  2. `auto = "light"` | `"medium"` | `"heavy"` preset configurable
  3. Validation set path configurable: `valset_path`
  4. Bayesian trial count configurable: `num_trials`
  5. Unit test: MIPROv2 config parses and constructs optimizer object without LLM call
- **Dependencies**: US-017
- **Estimated effort**: L

---

## US-019: KNNFewShot
- **As a** ML engineer
- **I want** to use KNN-based dynamic few-shot selection
- **So that** examples closest to the current input are selected at inference time
- **Acceptance Criteria**:
  1. `optimizer = "knn_few_shot"` selects this optimizer
  2. `k` (number of neighbors) configurable
  3. Embedding model configurable: `embedding_model = "text-embedding-3-small"`
  4. Example index built at compile time, cached to disk
  5. Unit test: KNN retrieves correct nearest example from a 5-example mock set
- **Dependencies**: US-011
- **Estimated effort**: L

---

## US-020: BestOfN
- **As a** developer
- **I want** to use `dspy.BestOfN` to sample N outputs and select the best
- **So that** quality-critical tasks get the best result at the cost of more LLM calls
- **Acceptance Criteria**:
  1. `module = "best_of_n"` wraps any DSPy module
  2. `n` configurable: `best_of_n = 5`
  3. Selection criterion uses configured metric function
  4. Cost warning logged when `n > 3`
  5. Unit test: BestOfN returns the highest-scoring mock output from N samples
- **Dependencies**: US-013, US-009
- **Estimated effort**: M

---

## US-021: Parallel Execution
- **As a** developer
- **I want** to run multiple DSPy module calls in parallel
- **So that** multi-step pipelines complete faster
- **Acceptance Criteria**:
  1. `parallel = true` in agent config enables `dspy.Parallel` execution
  2. `num_threads` configurable (default: 4)
  3. Errors from individual parallel branches logged without crashing the pipeline
  4. Results returned in deterministic order (input order preserved)
  5. Unit test: 3 parallel mock calls complete and results are ordered correctly
- **Dependencies**: US-007
- **Estimated effort**: M

---

### EPIC 6 — Expert / Finetune

---

## US-022: BootstrapFinetune
- **As a** ML engineer
- **I want** to run `BootstrapFinetune` to fine-tune a smaller model
- **So that** I can distill a capable DSPy program into a cheaper hosted model
- **Acceptance Criteria**:
  1. `optimizer = "bootstrap_finetune"` selects this optimizer
  2. Target model and provider configurable in `[dspy.finetune]` block
  3. Training data export path configurable
  4. Fine-tune job status polling with timeout
  5. Unit test: finetune config validation catches missing required fields
- **Dependencies**: US-012, US-014
- **Estimated effort**: XL

---

## US-023: BetterTogether
- **As a** ML engineer
- **I want** to use `BetterTogether` to jointly optimize prompts and weights
- **So that** I achieve the best possible performance by combining both strategies
- **Acceptance Criteria**:
  1. `optimizer = "better_together"` selects this optimizer
  2. Requires both a prompt optimizer and finetune target configured
  3. Alternating rounds configurable: `rounds = 2`
  4. Each round's metrics logged separately
  5. Unit test: BetterTogether config validates both sub-optimizer blocks are present
- **Dependencies**: US-018, US-022
- **Estimated effort**: XL

---

## US-024: MCP Integration
- **As a** platform operator
- **I want** DSPy modules to use MCP servers as tool sources
- **So that** DSPy agents can access the same MCP-backed tools as LangGraph agents
- **Acceptance Criteria**:
  1. `mcp_servers = ["test"]` in `[dspy.*]` config wires existing MCP servers as DSPy tools
  2. `MCPToolAdapter` converts MCP tool definitions to `dspy.Tool` objects
  3. MCP server lifecycle (start/stop) managed by existing platform infrastructure
  4. DSPy module calls MCP tools via the same `DSPyToolAdapter` from US-006
  5. Unit test: MCP adapter wraps mock MCP server and exposes its tools to DSPy
- **Dependencies**: US-006
- **Estimated effort**: L

---

## US-025: Ensemble + InferRules
- **As a** ML engineer
- **I want** to ensemble multiple DSPy programs and infer rules from their outputs
- **So that** I get robust predictions by combining diverse reasoning strategies
- **Acceptance Criteria**:
  1. `module = "ensemble"` in config accepts `modules = ["module_a", "module_b"]` list
  2. `infer_rules = true` flag enables `dspy.InferRules` post-processing
  3. Ensemble reduction strategy configurable: `reduce = "majority_vote"` | `"llm_judge"`
  4. Each sub-module result logged for traceability
  5. Unit test: ensemble of 3 mock modules returns majority vote output
- **Dependencies**: US-020, US-021
- **Estimated effort**: XL

---

## 3. TECHNICAL REQUIREMENTS

### 3.1 New Interfaces (ABCs)

```
src/agent/core/interfaces.py  ← extend existing file

DSPyModuleProvider(ABC)
  + compile(trainset, metric) -> CompiledModule
  + forward(**kwargs) -> dspy.Prediction
  + save(path: str) -> None
  + load(path: str) -> None

DSPyOptimizerProvider(ABC)
  + optimize(module, trainset, metric) -> CompiledModule

MetricProvider(ABC)
  + __call__(example, prediction, trace) -> float
```

### 3.2 New Providers (src/agent/providers/dspy/)

```
dspy/
  __init__.py
  lm_adapter.py        # DSPyLMAdapter — bridges LLMProvider → dspy.LM
  tool_adapter.py      # DSPyToolAdapter — wraps platform tools as dspy.Tool
  mcp_adapter.py       # MCPToolAdapter — wraps MCP servers as dspy.Tool
  module_factory.py    # ModuleFactory — predict|cot|react|refine|best_of_n|ensemble
  optimizer_factory.py # OptimizerFactory — labeled_few_shot|bootstrap|gepa|mipro_v2|knn|finetune
  adapter_factory.py   # AdapterFactory — chat|json|text
  example_loader.py    # ExampleLoader — JSONL → dspy.Example list
  metric_factory.py    # MetricFactory — exact_match|llm_judge|custom
```

### 3.3 Config Schema Extensions

**agents.toml additions:**
```toml
[agents.my_dspy_agent.dspy]
module = "chain_of_thought"        # predict|chain_of_thought|react|refine|best_of_n|ensemble
signature = "question -> answer"
adapter = "json"
examples_path = "data/examples.jsonl"
history_enabled = true
history_window = 10
tools = ["search_web"]
mcp_servers = ["test"]
parallel = false
refine_n = 3
best_of_n = 5
max_iters = 5                      # ReAct only

[[agents.my_dspy_agent.dspy.fields]]
name = "question"
type = "str"
description = "The user question"

[[agents.my_dspy_agent.dspy.fields]]
name = "answer"
type = "str"
description = "The final answer"

[agents.my_dspy_agent.dspy.optimize]
optimizer = "bootstrap_few_shot"
trainset_path = "data/train.jsonl"
valset_path   = "data/val.jsonl"
metric = "exact_match"
save_path = "models/dspy/my_agent.json"
max_bootstrapped_demos = 4
max_labeled_demos = 8
k = 3
num_trials = 20
auto = "light"
```

**config.toml additions:**
```toml
[components]
dspy_lm = "openai"   # mirrors existing llm provider key

[dspy]
enabled = true
cache_dir = ".data/dspy_cache"
```

### 3.4 ComponentRegistry Extensions

```
registry.create_dspy_module(agent_cfg) -> DSPyModuleProvider
registry.create_dspy_optimizer(optimize_cfg) -> DSPyOptimizerProvider
registry.get_metric(metric_name) -> MetricProvider
```

### 3.5 Backward Compatibility

- DSPy block in agent config is **optional**. Agents without `[agents.x.dspy]` block run exactly as today.
- `dspy` package import is **lazy** — only imported when a DSPy module is instantiated.
- No changes to existing `LLMProvider`, `MemoryProvider`, `SearchProvider` interfaces.

### 3.6 Design Patterns

| Concern | Pattern |
|---------|---------|
| Module selection | Strategy (DSPyModuleProvider ABC + concrete implementations) |
| Module creation | Factory (ModuleFactory.create(module_type, config)) |
| LLM bridging | Adapter (DSPyLMAdapter wraps LLMProvider) |
| Config loading | existing config.py + new `DspyConfig` dataclass |
| Persistence | Repository (ExampleLoader, save/load via DSPyModuleProvider) |
| Parallelism | dspy.Parallel wraps module list, thread count from config |

---

## 4. IMPLEMENTATION PLAN (2-week sprints)

### Sprint 1 — Foundation (US-001, 002, 003, 005)
**Goal:** DSPy LM wired to platform; basic Predict + Signature working from config

| Story | Effort | Owner | Notes |
|-------|--------|-------|-------|
| US-005 dspy.LM | M | Dev | First: bridges existing LLMProvider |
| US-001 Predict | M | Dev | Depends on LM adapter |
| US-002 Signature | S | Dev | Depends on Predict |
| US-003 Fields | S | Dev | Depends on Signature |

**Sprint capacity:** ~18-22 story pts | **Risk:** DSPy version pinning, API compatibility

---

### Sprint 2 — CoT + Tools (US-004, 006, 008, 015)
**Goal:** ChainOfThought usable; tools bridged; examples loadable; adapters in place

| Story | Effort | Owner | Notes |
|-------|--------|-------|-------|
| US-004 ChainOfThought | M | Dev | |
| US-006 Tool Integration | M | Dev | |
| US-008 Example Loader | S | Dev | |
| US-015 Adapters | S | Dev | |

**Sprint capacity:** ~18-22 pts | **Risk:** Tool interface mismatch between LangChain and DSPy

---

### Sprint 3 — ReAct + Metrics (US-007, 009, 010, 016)
**Goal:** Full ReAct agent from config; evaluate command working; history wired

| Story | Effort | Owner | Notes |
|-------|--------|-------|-------|
| US-007 ReAct | L | Dev | |
| US-009 Metrics | M | Dev | |
| US-010 Evaluate CLI | M | Dev | |
| US-016 History | M | Dev | |

**Sprint capacity:** ~22-26 pts | **Risk:** ReAct trace format inconsistencies across DSPy versions

---

### Sprint 4 — Optimization Basics (US-011, 012, 013, 014)
**Goal:** LabeledFewShot and BootstrapFewShot compiling; save/load; Refine working

| Story | Effort | Owner | Notes |
|-------|--------|-------|-------|
| US-011 LabeledFewShot | M | Dev | |
| US-012 BootstrapFewShot | L | Dev | |
| US-013 Refine | M | Dev | |
| US-014 Save/Load | M | Dev | |

**Sprint capacity:** ~22-26 pts | **Risk:** Bootstrap runtime is slow — needs async/background job

---

### Sprint 5 — Advanced Optimizers I (US-017, 018, 019)
**Goal:** GEPA and MIPROv2 runnable via CLI; KNN index building

| Story | Effort | Owner | Notes |
|-------|--------|-------|-------|
| US-017 GEPA | L | Dev | |
| US-018 MIPROv2 | L | Dev | |
| US-019 KNNFewShot | L | Dev | |

**Sprint capacity:** ~22-26 pts | **Risk:** MIPROv2 requires Bayesian lib (optuna); add to deps

---

### Sprint 6 — Advanced Optimizers II (US-020, 021, 024)
**Goal:** BestOfN and Parallel; MCP tools available to DSPy modules

| Story | Effort | Owner | Notes |
|-------|--------|-------|-------|
| US-020 BestOfN | M | Dev | |
| US-021 Parallel | M | Dev | |
| US-024 MCP Integration | L | Dev | |

**Sprint capacity:** ~18-22 pts | **Risk:** MCP lifecycle management with DSPy thread pool

---

### Sprint 7 — Expert Features I (US-022, 023)
**Goal:** Finetune pipeline end-to-end; BetterTogether alternating rounds

| Story | Effort | Owner | Notes |
|-------|--------|-------|-------|
| US-022 BootstrapFinetune | XL | Dev | Requires external finetune API access |
| US-023 BetterTogether | XL | Dev | Depends on US-022 |

**Sprint capacity:** full sprint | **Risk:** External finetune API latency and cost; needs mock mode

---

### Sprint 8 — Ensemble + Polish (US-025 + hardening)
**Goal:** Ensemble+InferRules; end-to-end integration tests; documentation

| Story | Effort | Owner | Notes |
|-------|--------|-------|-------|
| US-025 Ensemble+InferRules | XL | Dev | |
| Integration test suite | M | QA | All 25 features covered |
| Config validation docs | S | Tech Writer | |

---

### Dependency Graph (critical path)

```
US-005 → US-001 → US-002 → US-003 → US-004 → US-007 → US-021
                                              ↓
US-008 → US-009 → US-010                   US-013 → US-020 → US-025
              ↓
US-011 → US-012 → US-017 → US-018 → US-023
      ↓                                    ↑
US-014                  US-022 ────────────┘
      ↓
US-019

US-006 → US-007
      ↓
US-024

US-015 → US-016
```

---

## 5. EVALUATION CRITERIA

### Phase 1: Foundation (After Sprint 2)
| Metric | Target |
|--------|--------|
| All existing agent tests pass | 100% green |
| DSPy Predict returns structured output | ✓ |
| Config-only agent switch (no code change) | Verified by QA |
| Lazy import: startup time increase | < 50ms |

### Phase 2: Optimization (After Sprint 4)
| Metric | Target |
|--------|--------|
| BootstrapFewShot improves baseline score | ≥ 10% on eval dataset |
| Save/Load round-trip | Zero accuracy degradation |
| Evaluate CLI p95 latency (5-example dataset) | < 30s |
| No regressions on existing agents | 100% existing tests pass |

### Phase 3: Advanced Optimizers (After Sprint 6)
| Metric | Target |
|--------|--------|
| MIPROv2 vs BootstrapFewShot score delta | ≥ 5% gain on benchmark |
| Parallel execution speedup (4 threads) | ≥ 2× vs sequential |
| KNN example retrieval accuracy | Top-1 correct neighbor ≥ 80% |
| BestOfN quality vs single-sample | ≥ 15% improvement on LLM-judge |

### Phase 4: Expert (After Sprint 8)
| Metric | Target |
|--------|--------|
| BootstrapFinetune reduces cost per query | ≥ 30% cost reduction vs full model |
| BetterTogether vs MIPROv2 alone | ≥ 5% score improvement |
| Ensemble majority vote vs single module | ≥ 10% improvement on contested examples |
| Full test suite (unit + integration) | 100% pass, ≥ 80% coverage on new code |
| Documentation coverage | All 25 features have config examples |

### Cross-cutting Success Criteria
- **Backward compatibility**: zero breaking changes to existing agent configs
- **Config-only switching**: every DSPy feature togglable without code changes
- **Observability**: every DSPy module call logged with latency + token count
- **Error UX**: misconfigured DSPy blocks produce actionable error messages at load time

---

## 6. RISKS & MITIGATIONS

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| DSPy API breaking changes between versions | High | High | Pin exact version in pyproject.toml; review DSPy changelog each sprint |
| MIPROv2/optuna import increases package size | Medium | Low | Lazy import, optional extra: `pip install agent[dspy-advanced]` |
| Finetune API cost overruns | Medium | High | Mock mode for tests; cost cap config: `max_finetune_cost_usd` |
| LangChain ↔ DSPy tool interface mismatch | Medium | Medium | DSPyToolAdapter isolates the bridge; unit test each adapter |
| Optimization jobs too slow for CI | High | Medium | Separate `@pytest.mark.slow` marker; CI only runs fast tests |
