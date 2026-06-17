# Design: Data Platform Troubleshooting Multi-Agent System

## Architecture Overview

```mermaid
graph TD
    User[User Input] --> App[CLI App / pydantic-settings]
    App --> Config[Config Layer]
    Config --> Graph[Orchestrator Graph]

    Graph --> PlanCache{Search Plan Cache<br/>Long-term Memory}
    PlanCache -->|Found & Fresh| Execute[Execute Cached Plan]
    PlanCache -->|Not Found| Supervisor[Supervisor LLM Plans]

    Supervisor -->|"transfer_to_researcher"| R[researcher<br/>create_react_agent]
    Supervisor -->|"transfer_to_diagnostics"| D[diagnostics<br/>create_react_agent]
    Supervisor -->|"transfer_to_executor"| E[executor<br/>create_react_agent]
    Supervisor -->|"transfer_to_reporter"| P[reporter<br/>create_react_agent]

    Execute --> Verify{Verification Step}
    Verify -->|Pass| Save[Save Plan + Report]
    Verify -->|Fail| Replan{Replan<br/>max 2 attempts}
    Replan -->|New Plan| Execute
    Replan -->|Exhausted| Escalate[Escalate to Human]

    subgraph "Each Subagent (create_react_agent)"
        MemCheck[Search Agent Memory] --> Fresh{Fresh?}
        Fresh -->|Yes| UseCached[Use Cached Findings]
        Fresh -->|No/Missing| LLMCall[LLM + Tools]
        LLMCall --> SaveFindings[Save to Agent Memory]
        UseCached --> Return[Return Findings]
        SaveFindings --> Return
    end

    subgraph "Tool Sources"
        BuiltIn[Built-in Tools<br/>tools/]
        MCP[MCP Servers<br/>stdio / HTTP / SSE]
        Skills[Skills<br/>SKILL.md progressive disclosure]
    end

    Save --> Output[Stream Output to User]
```

### Orchestrator Pattern: langgraph-supervisor

We use the official `langgraph-supervisor` library which creates **separate handoff tools per agent** (`transfer_to_researcher`, `transfer_to_diagnostics`, etc.) instead of a generic `delegate_to(agent_name)` tool. This is more reliable because:
- LLM picks a **tool** (constrained by tool descriptions) not a **string** (unconstrained)
- Each tool description tells the LLM exactly when to use that agent
- Parallel execution: supervisor can emit multiple `transfer_to_X` calls in one turn

### Execution Lifecycle

```
Plan → Execute (parallel where possible) → Verify → Report (or Replan)
```

- **Plan**: Search plan cache first. If found & fresh, skip LLM. Otherwise LLM generates plan.
- **Execute**: Independent tasks run in parallel (same super-step). Dependent tasks run sequentially.
- **Verify**: Diagnostics agent re-checks that the fix actually worked (not just tool returned 200).
- **Report/Replan**: On success → save plan + write report. On failure → generate different plan (max 2 retries, then escalate).

### Retry Budget (No Infinite Loops)

| Level | Limit | On Exhaustion |
|-------|-------|---------------|
| Tool execution | 3 attempts | Agent reports tool failure |
| Verification | 1 re-check | Mark as failed |
| Replan | 2 different plans | Escalate to human |
| Total LLM calls | ~15 max | Hard stop |
| LangGraph recursion_limit | 25 | Graph terminates |

---

## Project Structure

```
ai-agent-langgraph/
├── pyproject.toml                    # uv project config, dependencies, scripts
├── uv.lock                           # uv lockfile
├── README.md
├── config.toml                       # App-level default settings
├── agents.toml                       # Agent harness definitions (A2A-compatible)
├── .env.example                      # Environment variable template
├── knowledge/                        # Pre-indexed knowledge docs (per namespace)
│   ├── airflow/
│   ├── glue/
│   └── databricks/
├── src/
│   └── agent/
│       ├── __init__.py
│       ├── app.py                    # CLI entrypoint & bootstrap
│       ├── config.py                 # Layered settings (pydantic-settings)
│       ├── logging.py                # structlog setup, agent-aware context
│       ├── llm.py                    # Multi-provider LLM factory
│       ├── state.py                  # LangGraph state schemas
│       ├── graph.py                  # Orchestrator graph (handoffs, routing)
│       ├── harness.py                # Generic AgentHarness class (THE core)
│       ├── memory.py                 # Mem0-based: knowledge + incident store
│       ├── permissions.py            # Tool permission model & session trust
│       ├── mcp.py                    # MCP client manager (all transports)
│       └── tools/                    # Built-in tool definitions
│           ├── __init__.py
│           ├── base.py              # Base tool class & registry
│           ├── search.py            # Web search (Tavily)
│           ├── filesystem.py        # File operations
│           ├── database.py          # DB queries
│           ├── airflow.py           # Airflow REST API
│           ├── glue.py              # AWS Glue (boto3)
│           └── databricks.py        # Databricks SDK
└── tests/                            # 1:1 mapping with src/
    ├── __init__.py
    ├── conftest.py
    ├── test_app.py
    ├── test_config.py
    ├── test_logging.py
    ├── test_llm.py
    ├── test_state.py
    ├── test_graph.py
    ├── test_harness.py
    ├── test_memory.py
    ├── test_permissions.py
    ├── test_mcp.py
    └── tools/
        ├── __init__.py
        ├── test_base.py
        ├── test_search.py
        ├── test_filesystem.py
        ├── test_database.py
        ├── test_airflow.py
        ├── test_glue.py
        └── test_databricks.py
```

---

## Component Descriptions

### `harness.py` — AgentHarness (The Core)

The single generic agent class. Takes configuration and builds a LangGraph subgraph.

```python
class AgentHarness:
    """Config-driven agent. One class, many instances."""

    def __init__(self, config: AgentConfig, llm, tool_registry, mcp_manager, memory_store, permission_manager, logger):
        # Builds a LangGraph subgraph from config:
        # - Binds system_prompt
        # - Resolves tools (built-in + MCP)
        # - Attaches Mem0 knowledge retrieval
        # - Applies permission level
        ...

    def as_node(self) -> Callable:
        """Returns a function usable as a node in the orchestrator graph."""
        ...
```

### `graph.py` — Orchestrator Graph

Assembles the full orchestrator StateGraph with handoff routing.

- Entry node: checks Mem0 for similar past incidents
- Orchestrator node: LLM reads all agent descriptions, decides delegation
- Agent nodes: each is an `AgentHarness.as_node()` instance
- Routing: conditional edges based on `active_agent` state + `Command` returns
- Loop: orchestrator → agent → orchestrator → next agent → END

### `memory.py` — Mem0 Memory Store

Unified memory layer using Mem0 for both knowledge and incidents.

- **Knowledge scope**: pre-indexed docs, scoped by `agent_id` (e.g., `agent_id="researcher"`)
- **Incident scope**: past resolutions, scoped by metadata `type=incident`
- Uses Qdrant embedded mode (no external server, local file storage)
- Hybrid search: semantic + BM25 keyword matching (built into Mem0 v2.0+)

### `mcp.py` — MCP Client Manager

Wraps `langchain-mcp-adapters` `MultiServerMCPClient`.

- Reads `[mcp_servers]` from `agents.toml`
- Supports all MCP transports: stdio, streamable HTTP, legacy SSE
- Environment variable interpolation in headers
- Loads tools at startup, makes them available per-agent

### `permissions.py` — Permission Model

Controls tool execution approval.

- `ToolPermission` enum: READ, WRITE
- `PermissionManager` class: tracks session trust, checks approval requirements
- Integrates with LangGraph `interrupt()` for write tools
- Session trust stored in graph state (resets per thread)

### `config.py` — Configuration

Layered settings using pydantic-settings.

- Priority: CLI > config.toml > env vars (AGENT_ prefix) > defaults
- `Settings(BaseSettings)` with `cli_parse_args=True`
- `AgentConfig` Pydantic model for parsing agents.toml entries
- Nested models for LLM, logging, memory configuration

### `llm.py` — LLM Factory

Multi-provider factory returning `BaseChatModel`.

- Providers: OpenAI (`ChatOpenAI`), Anthropic (`ChatAnthropic`), Ollama (`ChatOllama`)
- Config-driven defaults, overridable per-agent
- Returns common interface so agents are provider-agnostic

### `logging.py` — Structured Logging

structlog with JSON output and agent-aware context.

- `get_logger(agent_name, **context)` factory
- Processors: ISO8601 timestamp, level, agent, thread_id, node, event
- Supports JSON (production) and console (development) output formats

### `tools/base.py` — Tool Registry

Base tool class and registry for built-in tools.

- `ToolPermission` enum (READ, WRITE)
- `ToolRegistry` class: register, get_by_names, filter_by_permission
- Tools are standard LangChain `@tool` functions with metadata

---

## Agent Configuration Format (A2A-Compatible)

```toml
# agents.toml

[agents.researcher]
name = "Research Agent"
version = "1.0.0"
description = "Researches data platform issues by searching documentation and the web. Use when you need to find root causes, best practices, or understand error messages."
system_prompt = """You are a research specialist for data platform issues (Airflow, AWS Glue, Databricks).
Your job: find root causes by searching documentation and the web. Return structured findings."""
tools = ["search_web", "read_file"]
mcp_servers = ["docs"]
permission_level = "read_only"
memory_agent_id = "researcher"
tags = ["research", "documentation", "root-cause"]
input_modes = ["text/plain"]
output_modes = ["text/plain"]

[agents.diagnostics]
name = "Diagnostics Agent"
version = "1.0.0"
description = "Diagnoses issues by reading logs, checking system status, and querying metrics. Use when you need to verify a hypothesis or check current system state."
system_prompt = """You diagnose data platform issues by reading logs and checking system status.
Report findings with evidence. Never modify anything."""
tools = ["read_logs", "check_dag_status", "get_job_status", "get_cluster_info"]
mcp_servers = []
permission_level = "read_only"
memory_agent_id = "diagnostics"
tags = ["diagnostics", "logs", "monitoring"]
input_modes = ["text/plain"]
output_modes = ["text/plain"]

[agents.executor]
name = "Executor Agent"
version = "1.0.0"
description = "Executes fixes for data platform issues. Use when a root cause is confirmed and a fix needs to be applied. Requires human approval for write operations."
system_prompt = """You execute fixes for data platform issues. Always explain what you're about to do before doing it.
Only act on confirmed diagnoses."""
tools = ["trigger_dag", "clear_task", "restart_job", "start_glue_job"]
mcp_servers = []
permission_level = "write"
memory_agent_id = "executor"
tags = ["execution", "fix", "remediation"]
input_modes = ["text/plain"]
output_modes = ["text/plain"]

[agents.reporter]
name = "Reporter Agent"
version = "1.0.0"
description = "Summarizes investigation results into incident reports and saves them for future reference. Use after an issue is resolved."
system_prompt = """You summarize troubleshooting investigations into clear, structured incident reports.
Include: problem, root cause, steps taken, resolution, prevention recommendations."""
tools = ["save_incident"]
mcp_servers = []
permission_level = "read_only"
memory_agent_id = "reporter"
tags = ["reporting", "documentation", "incident"]
input_modes = ["text/plain"]
output_modes = ["text/plain", "application/json"]

# MCP Server definitions
[mcp_servers.docs]
transport = "stdio"
command = "python"
args = ["./mcp_servers/docs_server.py"]

[mcp_servers.monitoring]
transport = "http"
url = "http://localhost:8000/mcp"
headers = { Authorization = "Bearer ${MONITORING_TOKEN}" }
```

---

## Data Flow

### Troubleshooting Flow (Full Lifecycle)

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator (Supervisor)
    participant M as Long-term Memory (Mem0)
    participant R as Researcher Agent
    participant D as Diagnostics Agent
    participant E as Executor Agent
    participant P as Reporter Agent

    U->>O: "My Airflow DAG failed with OOM"

    Note over O,M: STEP 1: Check plan cache
    O->>M: Search plans for "Airflow OOM"
    alt Plan found & fresh
        M-->>O: Cached plan (steps + parallel groups)
        Note over O: Skip LLM planning call
    else No plan found
        M-->>O: No match
        Note over O: Supervisor LLM generates plan
    end

    Note over O,D: STEP 2: Execute (parallel where possible)
    par Parallel tasks (group 1)
        O->>R: transfer_to_researcher("Airflow OOM causes")
        R->>M: Search researcher memory
        alt Fresh findings cached
            M-->>R: Cached findings (skip web search)
        else Stale or missing
            R->>R: web_search + save findings to memory
        end
        R-->>O: Findings
    and
        O->>D: transfer_to_diagnostics("Read DAG logs")
        D->>M: Search diagnostics memory for "exit 137"
        D-->>O: Confirmed: OOM in task X
    end

    Note over O,E: STEP 3: Sequential task (group 2)
    O->>E: transfer_to_executor("Increase worker memory")
    E->>U: interrupt("Approve: increase memory to 4GB?")
    U->>E: resume("yes")
    E->>E: Apply fix
    E-->>O: Fix applied

    Note over O,D: STEP 4: Verification
    O->>D: transfer_to_diagnostics("Re-run DAG, confirm no OOM")
    alt Verification PASS
        D-->>O: DAG completed successfully
        O->>P: transfer_to_reporter("Write incident report")
        P->>M: Save plan + incident to memory
        P-->>O: Report generated
        O-->>U: Summary + saved for future
    else Verification FAIL
        D-->>O: Still OOMing
        Note over O: REPLAN (attempt 1 of 2)
        O->>O: LLM: "Plan A failed. Generate DIFFERENT approach."
        O->>E: New plan: reduce parallelism instead
        Note over O: Re-verify...
    end
```

### Configuration Priority Flow

```mermaid
graph LR
    CLI[CLI Args<br/>--llm-provider=anthropic] -->|Highest| Final[Final Config]
    TOML[config.toml<br/>llm_provider = 'openai'] -->|Second| Final
    ENV[Env Vars<br/>AGENT_LLM_PROVIDER=ollama] -->|Third| Final
    DEF[Defaults<br/>openai] -->|Lowest| Final
```

---

## Technology Choices

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Orchestration | LangGraph + langgraph-supervisor | Official supervisor pattern with separate handoff tools per agent, reliable routing |
| Configuration | pydantic-settings | Built-in CLI + env + TOML, type validation, same Pydantic ecosystem as LangChain |
| Logging | structlog | JSON-native, context binding per agent, compatible with LangChain internals |
| Memory/Knowledge | Mem0 (OSS) | Hybrid search (semantic + BM25), entity extraction, scoped memory, zero-infra with Qdrant embedded |
| MCP | langchain-mcp-adapters | Official library, supports stdio/HTTP/SSE, MultiServerMCPClient |
| Dependency Mgmt | uv | Fast, modern, lockfile support, src layout |
| Testing | pytest + pytest-asyncio | Standard, async support for LangGraph |
| Linting | ruff | Fast, replaces flake8+isort+black |
| Web Search | DuckDuckGo (ddgs) + Tavily | Free default (ddgs), premium option (Tavily), token-efficient output |
| Vector Store | Qdrant (embedded) | Used by Mem0, no external server needed, persistent local file |
| Skills | SKILL.md files | Progressive disclosure — catalog at startup, full content on demand |

---

## State Schemas

```python
from typing import Annotated, Literal
from typing_extensions import TypedDict, NotRequired
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage

class OrchestratorState(TypedDict):
    """Main graph state — used by langgraph-supervisor internally.
    The supervisor uses MessagesState. We extend with custom fields."""
    messages: Annotated[list[AnyMessage], add_messages]
    session_trust: NotRequired[list[str]]      # Tool categories approved this session
    active_agent: NotRequired[str]             # Currently active agent
    incident_context: NotRequired[dict]        # Retrieved plan/incident from memory
```

Note: With `langgraph-supervisor`, the graph state is managed internally.
Custom state fields (`session_trust`, `incident_context`) will be passed via
the supervisor prompt or injected as system messages rather than state keys.

---

## Handoff Pattern (langgraph-supervisor)

The orchestrator uses the official `langgraph-supervisor` library:

```python
from langgraph_supervisor import create_supervisor
from langgraph.prebuilt import create_react_agent

# Each agent is a create_react_agent with its own tools and prompt
researcher = create_react_agent(model=llm, tools=[search_web, fs_read], name="researcher", prompt="...")
diagnostics = create_react_agent(model=llm, tools=[fs_read], name="diagnostics", prompt="...")

# Supervisor gets separate handoff tools per agent (more reliable than generic delegate_to)
workflow = create_supervisor(
    agents=[researcher, diagnostics, executor, reporter],
    model=llm,
    prompt=supervisor_prompt,
    output_mode="last_message",  # context isolation: agents only return final answer
)
app = workflow.compile(checkpointer=InMemorySaver())
```

The supervisor's system prompt includes explicit routing instructions:
```
Routing guide:
- Use transfer_to_researcher when: need to find root causes, research docs, understand errors
- Use transfer_to_diagnostics when: need to check status, read logs, verify hypothesis
- Use transfer_to_executor when: root cause confirmed, need to apply a fix
- Use transfer_to_reporter when: investigation complete, need to summarize

When multiple tasks are independent, call multiple transfer_to_X tools in a SINGLE response.
They will execute in parallel. Only use sequential calls when one task depends on another's result.
```

---

## Long-term Memory Architecture (Cross-Session)

### Plan Cache (Orchestrator Level)
```python
# Namespace: ("plans",)
# Searched BEFORE asking LLM to plan
store.search(("plans",), query="Glue job OOM failure")

# Stored plan structure:
{
    "problem_pattern": "OOM / out of memory",
    "steps": [
        {"agent": "diagnostics", "task": "Read logs", "parallel_group": 1},
        {"agent": "researcher", "task": "Search causes", "parallel_group": 1},
        {"agent": "executor", "task": "Apply fix", "parallel_group": 2},
        {"agent": "reporter", "task": "Write report", "parallel_group": 3},
    ],
    "verification": {
        "agent": "diagnostics",
        "task": "Re-run and confirm no OOM",
        "success_criteria": ["No OOM in logs", "Task completes"]
    },
    "times_succeeded": 5,
    "success_rate": 0.83,
    "last_verified": "2026-05-31"
}
```

### Subagent Memory (Per-Agent Namespaces)
```python
# Each agent has its own memory namespace:
("researcher", "knowledge")   # cached research findings (max 7 days)
("diagnostics", "patterns")   # known log patterns (max 30 days)
("executor", "runbooks")      # proven fixes (max 14 days)

# Flow per agent:
# 1. Search own memory for task
# 2. If found & fresh → use directly (0 LLM calls)
# 3. If stale → re-research via web_search, update memory
# 4. If not found → full research, save to memory
```

### Freshness Rules
| Agent | Max Age | On Stale |
|-------|---------|----------|
| Researcher | 7 days | Re-search web |
| Diagnostics | 30 days | Quick verify |
| Executor | 14 days | Re-search for updated procedures |

### Failed Plan Memory
```python
# Plans that fail verification are saved with constraints:
{
    "verified": False,
    "failure_reason": "DPU increase alone insufficient for datasets > 100GB",
    "do_not_use_when": "dataset > 100GB",
    "superseded_by": "oom-glue-v2"
}
# System skips failed plans automatically on next similar query
```

---

## MCP Transport Support

| Transport | Config Key | Use Case | Implementation |
|-----------|-----------|----------|----------------|
| stdio | `transport = "stdio"` | Local tools (scripts, CLI) | Client spawns subprocess, communicates via stdin/stdout |
| Streamable HTTP | `transport = "http"` | Remote servers, APIs | HTTP POST/GET with optional SSE streaming |
| SSE (legacy) | `transport = "sse"` | Older remote servers | Backwards-compatible with 2024-11-05 spec |

All transports are handled by `langchain-mcp-adapters` `MultiServerMCPClient` which abstracts the transport layer.

---

## Logging Format

```json
{
  "timestamp": "2026-05-28T22:47:45.395+07:00",
  "level": "info",
  "agent": "researcher",
  "thread_id": "abc-123",
  "node": "tool_execution",
  "event": "tool_called",
  "tool": "search_web",
  "duration_ms": 342,
  "message": "Searched for 'Airflow DAG OOM causes'"
}
```
