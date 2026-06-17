# Tasks: Data Platform Troubleshooting Multi-Agent System

## Task 1: Project Scaffolding with uv

- [x] Set up project structure with `uv init --package`, src layout, and all directories
- **Objective**: Create the complete project skeleton with dependencies and verify it builds
- **Unit Tests**: `tests/test_app.py`
- **Use Case Tests (via CLI)**: `uv run agent --use-case <01..15>` — all 15 use cases compile
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - Package imports successfully with correct version
  - CLI entrypoint starts, logs startup event with version and provider
  - All 19 submodules are importable without errors
  - Core dependencies (langgraph, langchain, pydantic-settings, structlog, mem0) are installed
  - Project files exist (config.toml, agents.toml, knowledge/)
  - All 15 LangGraph use cases compile via `uv run agent --use-case <name>`
- **Verify**: `uv run pytest tests/test_app.py -v`

---

## Task 2: Configuration System (CLI → file → env)

- [x] Implement layered configuration with pydantic-settings
- **Objective**: Settings class with CLI > TOML > env > defaults priority
- **Unit Tests**: `tests/test_config.py`
- **Use Case Tests (via CLI)**: None (config is not a LangGraph feature)
- **Acceptance**:
  - Settings loads defaults when no config provided
  - TOML file values override defaults
  - Env vars (AGENT_ prefix) override TOML
  - CLI args override everything
  - AgentConfig parses agents.toml correctly (A2A-compatible fields)
  - Invalid config raises clear validation errors
- **Verify**: `uv run pytest tests/test_config.py -v`

---

## Task 3: Structured Logging

- [x] Set up structlog with JSON output and agent-aware context binding
- **Objective**: Consistent structured logging across all agents
- **Unit Tests**: `tests/test_logging.py`
- **Use Case Tests (via CLI)**: `uv run agent` (default), `AGENT_LOGGING__FORMAT=json uv run agent`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_cli_starts_and_logs`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_cli_json_format_via_env`
- **Acceptance**:
  - JSON format includes: timestamp, level, agent, event, message
  - Console format renders human-readable colored output
  - get_logger() binds agent name to all subsequent entries
  - Log level filtering works (debug hidden at info level)
  - CLI startup emits structured log with version and provider
- **Verify**: `uv run pytest tests/test_logging.py tests/test_app.py -v`

---

## Task 4: LLM Provider Factory

- [x] Create multi-provider LLM factory returning BaseChatModel
- **Objective**: Switch LLM providers via configuration without code changes
- **Unit Tests**: `tests/test_llm.py`
- **Use Case Tests (via CLI)**: `AGENT_LLM__PROVIDER=anthropic uv run agent`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_cli_provider_override_via_env`
- **Acceptance**:
  - Factory returns ChatOpenAI for provider="openai"
  - Factory returns ChatAnthropic for provider="anthropic"
  - Factory returns ChatOllama for provider="ollama"
  - Unknown provider raises ValueError with supported list
  - Config integration: factory uses settings defaults
- **Verify**: `uv run pytest tests/test_llm.py tests/test_app.py -v`

---

## Task 5: Tool System (Base + Registry + Permissions)

- [x] Build tool base class, registry, and permission model
- **Objective**: Centralized tool management with READ/WRITE permission classification
- **Unit Tests**: `tests/tools/test_base.py`, `tests/test_permissions.py`
- **Use Case Tests (via CLI)**: `uv run agent --use-case 03_tool_calling`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
  - `use_cases/tests/test_uc_16_tool_permissions.py` — end-to-end: READ auto-executes, WRITE triggers interrupt, session trust skips re-approval
- **Acceptance**:
  - ToolRegistry registers tools with name and permission level
  - get_by_names() returns correct subset of tools
  - filter_by_permission(READ) returns only read tools
  - PermissionManager.requires_approval() returns False for READ, True for WRITE
  - grant_session_trust() makes subsequent WRITE checks return False
  - Session trust is scoped (different categories independent)
  - READ tool is called when agent invokes it (verified via call_log)
  - WRITE tool triggers interrupt before executing
  - WRITE tool executes after approval, skips after rejection
- **Verify**: `uv run pytest tests/tools/test_base.py tests/test_permissions.py use_cases/tests/test_uc_16_tool_permissions.py tests/test_app.py -v`

---

## Task 6: Memory & Knowledge Store (Mem0)

- [x] Implement unified memory layer using Mem0 for knowledge and incidents
- **Objective**: Pre-index docs at startup, search knowledge per agent, store/retrieve incidents
- **Unit Tests**: `tests/test_memory.py`
- **Use Case Tests (via CLI)**: `uv run agent --use-case 10_memory`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - index_knowledge() indexes .md files from a directory
  - search_knowledge() returns relevant results scoped by agent_id
  - save_incident() stores incident data
  - search_incidents() finds similar past incidents
  - Different agent_ids are isolated (researcher doesn't see executor's knowledge)
- **Verify**: `uv run pytest tests/test_memory.py tests/test_app.py -v`

---

## Task 7: MCP Client Manager

- [x] Connect to configured MCP servers and load tools
- **Objective**: Support all MCP transports (stdio, HTTP, SSE) via static config
- **Unit Tests**: `tests/test_mcp.py`
- **Use Case Tests (via CLI)**: None (MCP is external integration, no standalone use case)
- **Acceptance**:
  - Parses MCP server config from agents.toml format
  - Interpolates env vars in headers (${VAR_NAME})
  - get_tools() returns LangChain-compatible tools from MCP server
  - Graceful failure: logs error and returns empty list if server unavailable
  - **MCP tools are registered in ToolRegistry with READ/WRITE permission from agents.toml config**
  - **PermissionManager enforces MCP tool permissions the same as built-in tools**
- **Verify**: `uv run pytest tests/test_mcp.py -v`

---

## Task 8: Agent Harness (The Core)

- [x] Build the generic, config-driven AgentHarness class
- **Objective**: Single class that becomes any specialized agent through configuration
- **Unit Tests**: `tests/test_harness.py`
- **Use Case Tests (via CLI)**:
  - `uv run agent --use-case 03_tool_calling` (ReAct loop)
  - `uv run agent --use-case 06_human_in_the_loop` (interrupt for write tools)
  - `uv run agent --use-case 15_runtime_context` (context injection)
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - Builds a working LangGraph subgraph from AgentConfig
  - Resolves tools from registry by name
  - Injects knowledge from Mem0 into context
  - ReAct loop: calls tools and returns final result
  - Permission check: read tools auto-execute, write tools trigger interrupt
  - as_node() returns callable usable in parent graph
  - **AgentLogger(agent_name=config.name, thread_id=thread_id) created per harness instance**
  - **PermissionManager(logger=agent_logger) wired into tool_node**
  - **agent_logger.thinking() called before each LLM invocation**
  - **agent_logger.completed() / agent_logger.error() called at end of execution**
  - **Every tool call, approval, rejection, session_trust event logged with agent name and thread_id**
- **Verify**: `uv run pytest tests/test_harness.py tests/test_app.py -v`

---

## Task 9: State Schemas & Orchestrator Graph

- [x] Define state schemas and build orchestrator with langgraph-supervisor
- **Objective**: Orchestrator that uses separate handoff tools per agent (transfer_to_X) for reliable routing
- **Unit Tests**: `tests/test_state.py`, `tests/test_graph.py`
- **Use Case Tests (via CLI)**:
  - `uv run agent --use-case 08_command` (Command routing)
  - `uv run agent --use-case 14_multi_agent_handoffs` (supervisor pattern)
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - OrchestratorState has: messages, active_agent, session_trust, incident_context
  - Uses `langgraph-supervisor` library with `create_supervisor()`
  - Each agent is `create_react_agent(model, tools, name, prompt)`
  - Supervisor gets separate handoff tools: transfer_to_researcher, transfer_to_diagnostics, etc.
  - `output_mode="last_message"` for context isolation
  - Checkpointer (InMemorySaver) for multi-turn persistence
  - Supervisor prompt includes routing guide per agent
  - Tests verify behavior (answer quality) not specific agent routing
  - **Orchestrator logs thinking event when deciding which agent to delegate to**
  - **session_trust from OrchestratorState passed to each AgentHarness so trust persists across agent handoffs**
- **Verify**: `uv run pytest tests/test_state.py tests/test_graph.py tests/test_app.py -v`

---

## Task 10: Long-term Memory (Plan Cache + Subagent Memory + Verification + Replan)

- [x] Implement cross-session plan cache, per-agent memory with freshness, verification step, and replan-on-failure
- **Objective**: Orchestrator reuses cached plans across sessions; subagents remember findings; verification confirms fix worked; replan if it didn't
- **Unit Tests**: `tests/test_memory.py` (extended), `tests/test_graph.py` (extended)
- **Use Case Tests (via CLI)**: `uv run agent --use-case 10_memory`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - **Plan Cache (Orchestrator)**:
    - Before planning, orchestrator searches long-term memory for similar past plans
    - If cached plan found with high confidence → skip LLM planning call, execute cached plan
    - If no cached plan → supervisor LLM plans normally
    - After successful verification → save plan to memory (with steps, parallel_groups, verification criteria)
    - After failed verification → save failure record with `failure_reason` and `do_not_use_when`
  - **Subagent Memory (Per-Agent)**:
    - Each agent searches its own namespace before calling LLM/tools
    - Namespace: `("researcher", "knowledge")`, `("diagnostics", "patterns")`, `("executor", "runbooks")`
    - If findings found and fresh (within max_age_days) → use directly, skip LLM
    - If findings stale → re-research via web_search, update memory
    - If not found → full research, save results to memory
    - Freshness: researcher=7d, diagnostics=30d, executor=14d
  - **Verification Step**:
    - After executor applies fix, diagnostics agent re-checks (not just tool success)
    - Verification has explicit success_criteria (e.g., "no OOM in new logs")
    - Verification result determines: report (pass) or replan (fail)
  - **Replan on Failure**:
    - On verification failure: pass failed plan + error to LLM
    - LLM must generate a DIFFERENT strategy (not repeat same steps)
    - Max 2 replan attempts, then escalate to human
    - Escalation message includes all attempted plans and their failures
  - **Retry Limits (No Infinite Loops)**:
    - Tool execution: max 3 attempts per tool
    - Verification: 1 re-check
    - Replan: max 2 different plans
    - Total LLM calls per problem: ~15 max
    - LangGraph recursion_limit: 25 (absolute safety net)
- **Verify**: `uv run pytest tests/test_memory.py tests/test_graph.py tests/test_app.py -v`

---

## Task 11: Human-in-the-Loop with Session Trust

- [x] Implement approval gates for write tools with session-level trust
- **Objective**: Write tools pause for approval; once approved, same category auto-executes
- **Unit Tests**: `tests/test_permissions.py` (extended), `tests/test_harness.py` (extended)
- **Use Case Tests (via CLI)**: `uv run agent --use-case 06_human_in_the_loop`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - Write tool triggers interrupt() with action description
  - Resume with "yes" executes tool and grants session trust
  - Resume with "no" skips tool
  - Subsequent same-category write tools auto-execute (session trust)
  - Read tools never trigger interrupt
  - **Audit log shows approval_requested (WARNING) before interrupt pauses**
  - **Audit log shows approved (INFO) after resume="yes"**
  - **Audit log shows rejected (WARNING) after resume="no"**
  - **Audit log shows session_trust (INFO) when second WRITE auto-executes**
- **Verify**: `uv run pytest tests/test_permissions.py tests/test_harness.py tests/test_app.py -v`

---

## Task 12: Streaming & Persistence

- [x] Add real-time streaming and multi-turn conversation persistence
- **Objective**: Token-by-token output and conversation continuity across sessions
- **Unit Tests**: `tests/test_graph.py` (extended)
- **Use Case Tests (via CLI)**:
  - `uv run agent --use-case 04_persistence` (checkpointer, thread_id)
  - `uv run agent --use-case 05_streaming` (stream modes, custom events)
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - graph.stream() yields node-level updates
  - Same thread_id maintains conversation context across invocations
  - Different thread_ids are isolated
  - Progress events show which agent is active
- **Verify**: `uv run pytest tests/test_graph.py tests/test_app.py -v`

---

## Task 13: Built-in Tool Implementations

- [x] Implement concrete tools for search, filesystem, and data platform APIs
- **Objective**: Real tool integrations for Airflow, Glue, Databricks + general tools
- **Unit Tests**: `tests/tools/test_search.py`, `tests/tools/test_filesystem.py`, `tests/tools/test_database.py`, `tests/tools/test_airflow.py`, `tests/tools/test_glue.py`, `tests/tools/test_databricks.py`
- **Use Case Tests (via CLI)**: `uv run agent --use-case 03_tool_calling`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - Each tool is callable and returns expected format
  - **Tool permission level (READ/WRITE) is defined per tool in the tool file as a default, but overridable via agents.toml**
  - Platform tools handle missing credentials gracefully
  - Mock implementations work without real API access
  - **PermissionManager enforces READ/WRITE on all built-in tools the same way**
  - **Audit log shows tool_calling event with permission=read or permission=write for every invocation**
- **Verify**: `uv run pytest tests/tools/ tests/test_app.py -v`

---

## Task 14: Parallel Execution, Caching & Time Travel

- [x] Demonstrate parallel fan-out, node caching, and advanced LangGraph features
- **Objective**: Parallel investigation via LLM parallel tool calls, cached results, fault tolerance
- **Unit Tests**: `tests/test_graph.py` (extended)
- **Use Case Tests (via CLI)**:
  - `uv run agent --use-case 09_send_map_reduce` (Send API fan-out)
  - `uv run agent --use-case 11_recursion_limit` (RemainingSteps)
  - `uv run agent --use-case 12_node_caching` (CachePolicy)
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - **Parallel Execution (Option A — prompt-driven)**:
    - Supervisor prompt instructs: "Call multiple transfer_to_X in one response when tasks are independent"
    - LangGraph runtime executes parallel tool calls in the same super-step
    - All results gathered before supervisor's next decision
    - Tests verify: multiple agents called, results combined in final answer
  - **Parallel Execution (Option B — LLMCompiler, future)**:
    - Planner generates task DAG with explicit dependencies
    - Task scheduler uses Send API for fan-out where deps are met
    - Aggregator node waits for all parallel branches
    - Joiner decides: respond or replan
  - **Node Caching**:
    - Repeated identical queries return cached results (CachePolicy)
    - Cache TTL configurable
  - **Fault Tolerance**:
    - Graceful degradation when approaching recursion limit (RemainingSteps)
    - Tool failures retry before failing (max 3 attempts, exponential backoff)
    - Graph never loops infinitely (recursion_limit=25)
  - **Time Travel**:
    - Replaying from a previous checkpoint works
    - State inspection via get_state()
- **Verify**: `uv run pytest tests/test_graph.py tests/test_app.py -v`

---

## Task 15: End-to-End Integration & CLI Polish

- [x] Wire everything together, polish CLI, full test suite
- **Objective**: Production-ready CLI with complete troubleshooting workflow
- **Unit Tests**: `tests/test_app.py` (extended)
- **Use Case Tests (via CLI)**: All 15 — `uv run agent --use-case <01..15>`
  - Tested by: `tests/test_app.py::TestCLIUseCases::test_all_use_cases_compile_via_cli`
- **Acceptance**:
  - `uv run agent --help` shows all options
  - `uv run agent --llm-provider=openai` starts interactive session
  - Full E2E: describe issue → research → diagnose → fix (with approval) → report → save
  - All tests pass
- **Verify**: `uv run pytest tests/ -v`

---

## Task 16: A2A-Ready Agent Service Layer

- [ ] Implement transport-agnostic AgentService interface and A2A Agent Card generation
- **Objective**: Orchestrator calls agents via AgentService interface; switching from local to remote to A2A requires only config change
- **Unit Tests**: `tests/test_services.py`, `tests/a2a/test_card.py`
- **Acceptance**:
  - **AgentService interface** (`src/agent/services.py`):
    - `AgentService` base class with `invoke(task, context) -> str` and `get_card() -> dict`
    - `LocalAgentService(config)` wraps `AgentHarness` in-process (current behavior)
    - `RemoteAgentService(url)` stub wrapping `RemoteGraph` (future)
    - `A2AAgentService(url)` stub wrapping HTTP POST /tasks (future)
  - **Agent Card** (`src/agent/a2a/card.py`):
    - `generate_card(config: AgentConfig) -> dict` produces A2A-compatible JSON
    - Fields: name, version, description, skills (from tools), input_modes, output_modes, auth
    - Card is servable at `/.well-known/agent.json`
  - **Orchestrator integration**:
    - `graph.py` uses `AgentService.invoke()` instead of calling `create_react_agent` directly
    - Transport mode configurable per agent in `agents.toml` (`transport = "local"` default)
  - **No breaking changes**:
    - All existing tests still pass
    - `AgentHarness` remains the single generic agent class
    - No separate class per agent role
- **Verify**: `uv run pytest tests/test_services.py tests/a2a/ tests/test_graph.py -v`
