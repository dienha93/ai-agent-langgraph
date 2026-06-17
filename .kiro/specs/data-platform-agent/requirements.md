# Requirements: Data Platform Troubleshooting Multi-Agent System

## Overview

Build a configurable AI agent system using LangGraph (Python) for troubleshooting Data Platform issues (Airflow, AWS Glue, Databricks). Uses a single generic agent harness class configured via TOML, orchestrator/supervisor pattern with LangGraph handoffs, Mem0 for knowledge and incident memory, MCP tool integration, and multi-LLM provider support.

---

## Requirement 1: Agent Harness (Generic Configurable Agent)

### User Story
As a developer, I want a single generic agent class that becomes specialized through configuration, so that I can create new agents by adding a TOML section instead of writing new code.

### Acceptance Criteria

- WHEN an agent configuration is defined in agents.toml
  THE SYSTEM SHALL instantiate an AgentHarness with the specified system prompt, tools, MCP servers, permissions, and memory scopes

- WHEN an agent is invoked
  THE SYSTEM SHALL execute a ReAct loop (LLM → tool call → observe → loop) until the task is complete or the agent decides to return

- WHEN an agent needs knowledge
  THE SYSTEM SHALL retrieve relevant memories from Mem0 scoped by the agent's configured agent_id

- WHEN an agent completes execution
  THE SYSTEM SHALL return structured results to the caller with a summary of actions taken

- WHEN an agent encounters an error during tool execution
  THE SYSTEM SHALL log the error, skip the failed tool, and continue reasoning

---

## Requirement 2: Orchestrator with Handoff Routing

### User Story
As a user, I want to describe a data platform issue and have the system automatically determine which specialized agent should handle each part of the investigation, so that complex issues are resolved efficiently.

### Acceptance Criteria

- WHEN a user submits a troubleshooting request
  THE SYSTEM SHALL search long-term memory for a cached resolution plan before calling the LLM to plan

- WHEN a cached plan is found with high confidence
  THE SYSTEM SHALL reuse that plan and skip the LLM planning call

- WHEN no cached plan is found
  THE SYSTEM SHALL use the supervisor LLM to generate a plan and delegate to agents

- WHEN multiple tasks in the plan are independent
  THE SYSTEM SHALL execute them in parallel (supervisor emits multiple tool calls in one turn)

- WHEN tasks have dependencies
  THE SYSTEM SHALL execute them sequentially (wait for dependent results)

- WHEN the orchestrator delegates to an agent
  THE SYSTEM SHALL use langgraph-supervisor's separate handoff tools (transfer_to_<agent_name>) for reliable routing

- WHEN an agent completes its task
  THE SYSTEM SHALL return control to the supervisor for next-step decision

- WHEN all execution steps are complete
  THE SYSTEM SHALL run a verification step to confirm the fix actually worked (not just tool success)

- WHEN verification fails
  THE SYSTEM SHALL replan with a DIFFERENT strategy (not repeat the same plan)

- WHEN replanning
  THE SYSTEM SHALL pass the failed plan and error to the LLM with instruction to try a different approach

- WHEN max retry limit (2 replans) is reached
  THE SYSTEM SHALL escalate to human with a summary of all attempted plans and their failures

- WHEN a plan succeeds verification
  THE SYSTEM SHALL save the plan to long-term memory for future reuse and delegate to reporter

---

## Requirement 3: Multi-LLM Provider Support

### User Story
As a developer, I want to switch between LLM providers (OpenAI, Anthropic, Ollama) via configuration, so that I can use the best model for my needs without code changes.

### Acceptance Criteria

- WHEN a provider is specified in configuration
  THE SYSTEM SHALL create the appropriate chat model (OpenAI, Anthropic, or Ollama)

- WHEN no provider is specified
  THE SYSTEM SHALL use the default provider from config.toml

- WHEN an unsupported provider is specified
  THE SYSTEM SHALL raise a clear error with the list of supported providers

- WHEN provider credentials are missing
  THE SYSTEM SHALL raise a clear error indicating which environment variable is needed

---

## Requirement 4: Tool System with Permissions

### User Story
As a user, I want read-only tools to execute automatically but write tools to require my approval, so that the agent cannot make destructive changes without my consent.

### Acceptance Criteria

- WHEN a tool is classified as READ
  THE SYSTEM SHALL execute it without human approval

- WHEN a tool is classified as WRITE
  THE SYSTEM SHALL pause execution and request human approval via interrupt()

- WHEN a user approves a write tool in a session
  THE SYSTEM SHALL grant session-level trust for that tool category and skip future approvals in the same session

- WHEN a user rejects a tool action
  THE SYSTEM SHALL skip the tool and return control to the orchestrator

- WHEN a tool is registered
  THE SYSTEM SHALL require a permission level (READ or WRITE) to be specified

---

## Requirement 5: MCP Integration

### User Story
As a developer, I want to connect external MCP servers to provide additional tools to agents, so that I can extend agent capabilities without modifying the codebase.

### Acceptance Criteria

- WHEN MCP servers are configured in agents.toml
  THE SYSTEM SHALL connect to them at startup using the specified transport (stdio, streamable HTTP, or SSE)

- WHEN an agent's config references MCP servers
  THE SYSTEM SHALL load tools from those servers and make them available alongside built-in tools

- WHEN an MCP server connection fails
  THE SYSTEM SHALL log the error and continue without those tools

- WHEN MCP server headers contain environment variable references (e.g., ${TOKEN})
  THE SYSTEM SHALL interpolate them from the environment

---

## Requirement 6: Memory & Knowledge (Mem0)

### User Story
As a user, I want the agent to learn from past incidents, cache resolution plans, and have each subagent remember its findings across sessions, so that repeated issues are resolved instantly without wasting LLM tokens.

### Acceptance Criteria

- WHEN the application starts
  THE SYSTEM SHALL pre-index knowledge documents from the knowledge/ directory into Mem0 scoped by agent_id

- WHEN an agent needs context
  THE SYSTEM SHALL search its own memory namespace for cached findings before calling LLM or web search

- WHEN cached findings are found and fresh (within max_age_days)
  THE SYSTEM SHALL use cached findings directly, skipping LLM reasoning and web search

- WHEN cached findings are stale (beyond max_age_days)
  THE SYSTEM SHALL re-research via web search and update the memory with fresh results

- WHEN an agent produces findings (research results, diagnostic patterns, proven fixes)
  THE SYSTEM SHALL save them to long-term memory under the agent's namespace for future reuse

- WHEN an issue is resolved and verified
  THE SYSTEM SHALL save the full resolution plan (steps, parallel groups, verification criteria) to plan cache

- WHEN a resolution plan fails verification
  THE SYSTEM SHALL save the failure record with reason and "do_not_use_when" constraints

- WHEN a similar issue is detected in plan cache
  THE SYSTEM SHALL reuse the cached plan to skip the LLM planning call entirely

- WHEN knowledge documents are updated
  THE SYSTEM SHALL re-index them on the next application startup

- Memory namespaces per agent:
  - `("researcher", "knowledge")` — cached research findings with timestamps
  - `("diagnostics", "patterns")` — known log patterns and their meanings
  - `("executor", "runbooks")` — proven fix steps for known issues
  - `("plans",)` — cached resolution plans (orchestrator level)

- Freshness rules:
  - Researcher: max 7 days
  - Diagnostics: max 30 days
  - Executor: max 14 days

---

## Requirement 7: Configuration (CLI → file → env)

### User Story
As a developer, I want configuration to be layered (CLI overrides file overrides env overrides defaults), so that I can easily override settings for different environments.

### Acceptance Criteria

- WHEN CLI arguments are provided
  THE SYSTEM SHALL use them with highest priority

- WHEN a config.toml file exists
  THE SYSTEM SHALL load it with second priority

- WHEN environment variables with AGENT_ prefix exist
  THE SYSTEM SHALL use them with third priority

- WHEN no value is provided from any source
  THE SYSTEM SHALL use default values

- WHEN --help is passed
  THE SYSTEM SHALL display all available configuration options with descriptions and defaults

---

## Requirement 8: Structured Logging

### User Story
As a developer, I want all agent actions logged in a consistent structured JSON format, so that I can easily search, filter, and monitor agent behavior.

### Acceptance Criteria

- WHEN any agent performs an action
  THE SYSTEM SHALL log it in structured JSON format with fields: timestamp, level, agent, thread_id, node, event, message

- WHEN log level is configured
  THE SYSTEM SHALL filter logs accordingly

- WHEN an agent is instantiated
  THE SYSTEM SHALL bind the agent name to all subsequent log entries from that agent

- WHEN console output format is selected
  THE SYSTEM SHALL render logs in human-readable colored format instead of JSON

---

## Requirement 9: Streaming & Persistence

### User Story
As a user, I want to see agent responses streaming in real-time and have conversations persist across sessions, so that I get immediate feedback and can continue troubleshooting later.

### Acceptance Criteria

- WHEN the agent is processing
  THE SYSTEM SHALL stream tokens in real-time to the user

- WHEN a conversation uses the same thread_id
  THE SYSTEM SHALL maintain context across invocations via checkpointing

- WHEN the agent delegates to a sub-agent
  THE SYSTEM SHALL stream progress updates indicating which agent is active

- WHEN a session is interrupted
  THE SYSTEM SHALL resume from the last checkpoint when the same thread_id is used

---

## Requirement 10: Advanced LangGraph Features

### User Story
As a developer, I want the system to demonstrate all LangGraph capabilities (parallel execution, plan caching, verification, replan, fault tolerance), so that I master the framework incrementally.

### Acceptance Criteria

- WHEN multiple tasks in a plan are independent (no dependencies between them)
  THE SYSTEM SHALL execute them in parallel via LLM parallel tool calls (multiple transfer_to_X in one supervisor turn)

- WHEN all parallel tasks complete
  THE SYSTEM SHALL gather all results before the supervisor decides the next step

- WHEN a resolution plan exists in long-term memory
  THE SYSTEM SHALL skip the LLM planning call and execute the cached plan directly

- WHEN a plan is executed
  THE SYSTEM SHALL run a verification step (diagnostics agent re-checks) to confirm the fix actually worked

- WHEN verification fails
  THE SYSTEM SHALL replan with a different strategy (pass failed plan + error to LLM)

- WHEN max replan attempts (2) are exhausted
  THE SYSTEM SHALL escalate to human with summary of all attempted approaches

- WHEN execution approaches the recursion limit
  THE SYSTEM SHALL gracefully degrade using RemainingSteps

- WHEN a tool call fails due to a transient error
  THE SYSTEM SHALL retry with exponential backoff (max 3 attempts per tool)

- WHEN time travel is requested
  THE SYSTEM SHALL allow replaying from a previous checkpoint

- Retry budget per problem:
  - Tool execution: 3 attempts per tool
  - Verification: 1 re-check
  - Replan: max 2 different plans
  - Total max LLM calls: ~15 (hard stop)
  - LangGraph recursion_limit: 25 (absolute safety net)

---

## Requirement 11: Data Platform Tools

### User Story
As a data platform engineer, I want the agent to interact with Airflow, AWS Glue, and Databricks, so that it can diagnose and fix issues in my actual infrastructure.

### Acceptance Criteria

- WHEN troubleshooting Airflow
  THE SYSTEM SHALL provide tools for: get DAG status (READ), get task logs (READ), trigger DAG (WRITE), clear task (WRITE)

- WHEN troubleshooting AWS Glue
  THE SYSTEM SHALL provide tools for: get job run status (READ), get error logs (READ), start job run (WRITE)

- WHEN troubleshooting Databricks
  THE SYSTEM SHALL provide tools for: get job status (READ), get cluster info (READ), restart cluster (WRITE)

- WHEN platform API credentials are not configured
  THE SYSTEM SHALL skip those tools and log a warning at startup

---

## Requirement 12: A2A-Compatible Agent Descriptions

### User Story
As a developer, I want agent descriptions to follow the A2A Agent Card format, so that the system is future-proof for cross-system agent communication.

### Acceptance Criteria

- WHEN an agent is defined
  THE SYSTEM SHALL include A2A Agent Card-compatible fields: name, version, description, tags, input_modes, output_modes

- WHEN the orchestrator needs to select an agent
  THE SYSTEM SHALL use the description field to determine capability match

- WHEN agent capabilities are queried
  THE SYSTEM SHALL return a JSON structure compatible with A2A AgentCard schema

---

## Requirement 13: A2A-Ready Agent Service Layer

### User Story
As a developer, I want the orchestrator to call agents through a transport-agnostic interface, so that I can switch from in-process to remote (RemoteGraph) to A2A protocol without changing orchestrator code.

### Acceptance Criteria

- WHEN the orchestrator needs to call an agent
  THE SYSTEM SHALL use an `AgentService` interface (not call AgentHarness or create_react_agent directly)

- WHEN running in development mode
  THE SYSTEM SHALL use `LocalAgentService` which wraps `AgentHarness(config)` in-process

- WHEN running in production with remote agents
  THE SYSTEM SHALL support `RemoteAgentService` which calls agents via `RemoteGraph(url)` over HTTP

- WHEN running with A2A-compatible external agents
  THE SYSTEM SHALL support `A2AAgentService` which calls agents via HTTP POST /tasks following A2A protocol

- WHEN an agent is configured in agents.toml
  THE SYSTEM SHALL be able to generate an A2A-compatible Agent Card JSON from that config (name, version, description, skills, input_modes, output_modes)

- WHEN `/.well-known/agent.json` is requested
  THE SYSTEM SHALL serve the Agent Card for the requested agent service

- WHEN switching transport mode
  THE SYSTEM SHALL require only a config change (e.g., `transport = "local"` vs `transport = "remote"` vs `transport = "a2a"` in agents.toml), no code changes to the orchestrator

- Design constraints:
  - One `AgentHarness` class remains THE universal agent (config makes it specialized)
  - `AgentService` is the transport abstraction only (Local/Remote/A2A)
  - No separate class per agent role (researcher, diagnostics, etc.)
  - Agent Card generated from existing `agents.toml` fields (already A2A-compatible)
