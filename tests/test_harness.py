"""Tests for agent.harness — validates Task 8: Agent Harness.

Acceptance criteria:
- Builds a working LangGraph subgraph from AgentConfig
- Resolves tools from registry by name
- ReAct loop: calls tools and returns final result
- Permission check: read tools auto-execute, write tools trigger interrupt
- as_node() returns callable usable in parent graph
- AgentLogger + PermissionManager wired with audit logging
- thinking() called before LLM, completed()/error() at end
"""

import io
import json
import pytest
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command


def _make_config(tools=None, permission_level="read_only"):
    from agent.config import AgentConfig
    return AgentConfig(
        name="TestAgent",
        version="1.0.0",
        description="A test agent",
        system_prompt="You are a test agent.",
        tools=tools or [],
        mcp_servers=[],
        permission_level=permission_level,
        memory_agent_id="test",
        tags=[],
        input_modes=["text/plain"],
        output_modes=["text/plain"],
    )


class TestAgentHarnessBuilds:
    def test_builds_from_config(self):
        """Input: AgentConfig with no tools
        Expected: AgentHarness instantiates without error
        Why: Core requirement — harness must build from config."""
        from agent.harness import AgentHarness
        harness = AgentHarness(_make_config())
        assert harness is not None

    def test_as_node_returns_callable(self):
        """Input: harness.as_node()
        Expected: returns a callable
        Why: Harness must be usable as a LangGraph node in the orchestrator."""
        from agent.harness import AgentHarness
        harness = AgentHarness(_make_config())
        assert callable(harness.as_node())


class TestToolResolution:
    def test_resolves_tools_from_registry(self):
        """Input: AgentConfig with tools=["fs_read"], registry has fs_read registered
        Expected: harness has fs_read available
        Why: Tools come from registry by name — config-driven."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission
        from agent.tools.filesystem import fs_read

        registry = ToolRegistry()
        registry.register("fs_read", ToolPermission.READ, fs_read)

        harness = AgentHarness(_make_config(tools=["fs_read"]), tool_registry=registry)
        assert "fs_read" in [t.name for t in harness.tools]

    def test_unknown_tool_skipped_gracefully(self):
        """Input: AgentConfig with tools=["nonexistent_tool"]
        Expected: harness builds without error, tool silently skipped
        Why: Platform tools (Airflow, Glue) not yet implemented — must not crash."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry

        registry = ToolRegistry()
        harness = AgentHarness(_make_config(tools=["nonexistent_tool"]), tool_registry=registry)
        # Should build without raising — unknown tools are skipped
        assert harness is not None
        assert len(harness.tools) == 0  # no tools resolved


class TestReActLoop:
    """ReAct loop: LLM → tool call → observe → loop → final answer."""

    def test_read_tool_auto_executes(self):
        """Input: simulated LLM calls fs_read (READ), then returns final answer
        Expected: tool executes without interrupt, final message returned
        Why: READ tools auto-execute — no approval needed."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission

        call_log = []

        @tool
        def mock_read(query: str) -> str:
            """Read something."""
            call_log.append(f"read:{query}")
            return f"result:{query}"

        registry = ToolRegistry()
        registry.register("mock_read", ToolPermission.READ, mock_read)

        harness = AgentHarness(
            _make_config(tools=["mock_read"]),
            tool_registry=registry,
            llm_responses=[
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "mock_read", "args": {"query": "test"}}]),
                AIMessage(content="Done: result:test"),
            ],
        )

        config = {"configurable": {"thread_id": "t-read"}}
        result = harness.invoke({"messages": [HumanMessage(content="read test")], "session_trust": []}, config)
        assert "read:test" in call_log
        assert result["messages"][-1].content == "Done: result:test"

    def test_write_tool_triggers_interrupt(self):
        """Input: simulated LLM calls execute_bash (WRITE)
        Expected: graph pauses at interrupt, tool NOT called
        Why: WRITE tools require human approval before executing."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission

        call_log = []

        @tool
        def mock_write(cmd: str) -> str:
            """Execute something."""
            call_log.append(f"write:{cmd}")
            return "done"

        registry = ToolRegistry()
        registry.register("mock_write", ToolPermission.WRITE, mock_write)

        harness = AgentHarness(
            _make_config(tools=["mock_write"], permission_level="write"),
            tool_registry=registry,
            llm_responses=[
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "mock_write", "args": {"cmd": "rm -rf"}}]),
            ],
        )

        config = {"configurable": {"thread_id": "t-write"}}
        harness.invoke({"messages": [HumanMessage(content="do it")], "session_trust": []}, config)

        assert "write:rm -rf" not in call_log
        state = harness.get_state(config)
        assert state.next == ("tools",)

    def test_write_tool_executes_after_approval(self):
        """Input: WRITE tool → user approves with Command(resume='yes')
        Expected: tool executes, final answer returned
        Why: Approval unblocks interrupt and runs the tool."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission

        call_log = []

        @tool
        def mock_write(cmd: str) -> str:
            """Execute something."""
            call_log.append(f"write:{cmd}")
            return "executed"

        registry = ToolRegistry()
        registry.register("mock_write", ToolPermission.WRITE, mock_write)

        harness = AgentHarness(
            _make_config(tools=["mock_write"], permission_level="write"),
            tool_registry=registry,
            llm_responses=[
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "mock_write", "args": {"cmd": "deploy"}}]),
                AIMessage(content="Deployed successfully"),
            ],
        )

        config = {"configurable": {"thread_id": "t-approve"}}
        harness.invoke({"messages": [HumanMessage(content="deploy")], "session_trust": []}, config)
        result = harness.invoke(Command(resume="yes"), config)

        assert "write:deploy" in call_log
        assert result["messages"][-1].content == "Deployed successfully"


class TestAuditLogging:
    """AgentLogger + PermissionManager emit audit events."""

    def test_thinking_logged_before_llm(self):
        """Input: harness invoked
        Expected: 'thinking' event in JSON logs before tool_calling
        Why: Task 8 requires thinking() called before each LLM invocation."""
        from agent.harness import AgentHarness
        from agent.logging import setup_logging

        output = io.StringIO()
        setup_logging(level="info", format="json", output=output)

        harness = AgentHarness(
            _make_config(),
            llm_responses=[AIMessage(content="hello")],
        )
        config = {"configurable": {"thread_id": "t-log"}}
        harness.invoke({"messages": [HumanMessage(content="hi")], "session_trust": []}, config)

        events = [json.loads(l) for l in output.getvalue().strip().splitlines() if l.strip()]
        event_names = [e["event"] for e in events]
        assert "thinking" in event_names

    def test_completed_logged_at_end(self):
        """Input: harness completes successfully
        Expected: 'completed' event in JSON logs
        Why: Task 8 requires completed() called when agent finishes."""
        from agent.harness import AgentHarness
        from agent.logging import setup_logging

        output = io.StringIO()
        setup_logging(level="info", format="json", output=output)

        harness = AgentHarness(
            _make_config(),
            llm_responses=[AIMessage(content="done")],
        )
        config = {"configurable": {"thread_id": "t-done"}}
        harness.invoke({"messages": [HumanMessage(content="go")], "session_trust": []}, config)

        events = [json.loads(l) for l in output.getvalue().strip().splitlines() if l.strip()]
        event_names = [e["event"] for e in events]
        assert "completed" in event_names


class TestGapFixes:
    """Tests for the 5 gaps identified in the gap analysis."""

    def test_knowledge_injected_from_memory_store(self):
        """Gap 1: Mem0 knowledge injection.
        Input: memory_store with knowledge, harness invoked with a query
        Expected: knowledge context appears in system message sent to LLM
        Why: Requirement 1 — agent SHALL retrieve memories from Mem0 scoped by agent_id."""
        from agent.harness import AgentHarness

        captured_messages = []

        class MockMemoryStore:
            def search_knowledge(self, query, agent_id, top_k=3):
                return [f"Relevant: {query} for {agent_id}"]

        class MockLLM:
            def bind_tools(self, tools):
                return self
            def invoke(self, msgs):
                captured_messages.extend(msgs)
                return AIMessage(content="answer")

        harness = AgentHarness(
            _make_config(),
            llm=MockLLM(),
            memory_store=MockMemoryStore(),
        )
        config = {"configurable": {"thread_id": "t-mem"}}
        harness.invoke({"messages": [HumanMessage(content="airflow issue")], "session_trust": []}, config)

        system_msg = captured_messages[0]
        assert "Relevant: airflow issue" in system_msg.content

    def test_tool_error_handled_gracefully(self):
        """Gap 4: Error handling in tool_node.
        Input: tool that raises an exception
        Expected: error logged, loop continues, no crash
        Why: Requirement 1 — agent SHALL log error, skip failed tool, continue reasoning."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission

        @tool
        def broken_tool(x: str) -> str:
            """A tool that always fails."""
            raise RuntimeError("tool exploded")

        registry = ToolRegistry()
        registry.register("broken_tool", ToolPermission.READ, broken_tool)

        harness = AgentHarness(
            _make_config(tools=["broken_tool"]),
            tool_registry=registry,
            llm_responses=[
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "broken_tool", "args": {"x": "test"}}]),
                AIMessage(content="Handled the error"),
            ],
        )
        config = {"configurable": {"thread_id": "t-err"}}
        result = harness.invoke({"messages": [HumanMessage(content="go")], "session_trust": []}, config)

        # Should not crash, should return final message
        assert result["messages"][-1].content == "Handled the error"
        # Error message should be in tool result
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert any("failed" in m.content.lower() for m in tool_msgs)

    def test_mcp_manager_none_safe(self):
        """Gap 2: MCP tools — None is safe.
        Input: mcp_manager=None (default)
        Expected: harness builds without error, no MCP tools
        Why: MCP is optional — harness must work without it."""
        from agent.harness import AgentHarness

        harness = AgentHarness(_make_config(), mcp_manager=None)
        assert harness is not None
        assert harness.tools == []

    def test_memory_store_none_safe(self):
        """Gap 1: memory_store=None is safe.
        Input: memory_store=None (default)
        Expected: harness builds and runs without error
        Why: Memory is optional — harness must work without it."""
        from agent.harness import AgentHarness

        harness = AgentHarness(
            _make_config(),
            memory_store=None,
            llm_responses=[AIMessage(content="ok")],
        )
        config = {"configurable": {"thread_id": "t-nomem"}}
        result = harness.invoke({"messages": [HumanMessage(content="hi")], "session_trust": []}, config)
        assert result["messages"][-1].content == "ok"


class TestHumanInTheLoop:
    """Task 11: HITL with session trust — rejection, session trust propagation, audit logs."""

    def test_write_tool_rejected_skips_execution(self):
        """Input: WRITE tool → user rejects with Command(resume='no')
        Expected: tool NOT executed, rejection message in results
        Why: Task 11 — resume="no" skips tool."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission

        call_log = []

        @tool
        def dangerous_tool(cmd: str) -> str:
            """Dangerous operation."""
            call_log.append(f"exec:{cmd}")
            return "done"

        registry = ToolRegistry()
        registry.register("dangerous_tool", ToolPermission.WRITE, dangerous_tool)

        harness = AgentHarness(
            _make_config(tools=["dangerous_tool"], permission_level="write"),
            tool_registry=registry,
            llm_responses=[
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "dangerous_tool", "args": {"cmd": "drop db"}}]),
                AIMessage(content="Skipped the operation"),
            ],
        )

        config = {"configurable": {"thread_id": "t-reject"}}
        harness.invoke({"messages": [HumanMessage(content="do it")], "session_trust": []}, config)
        # Resume with "no"
        result = harness.invoke(Command(resume="no"), config)

        assert "exec:drop db" not in call_log
        assert result["messages"][-1].content == "Skipped the operation"

    def test_session_trust_skips_second_approval(self):
        """Input: first WRITE approved → second WRITE auto-executes
        Expected: second tool runs without interrupt
        Why: Task 11 — session trust grants auto-execute for same tool."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission

        call_log = []

        @tool
        def deploy_tool(env: str) -> str:
            """Deploy to environment."""
            call_log.append(f"deploy:{env}")
            return f"deployed to {env}"

        registry = ToolRegistry()
        registry.register("deploy_tool", ToolPermission.WRITE, deploy_tool)

        harness = AgentHarness(
            _make_config(tools=["deploy_tool"], permission_level="write"),
            tool_registry=registry,
            llm_responses=[
                # First call — will trigger interrupt
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "deploy_tool", "args": {"env": "staging"}}]),
                AIMessage(content="Deployed to staging"),
                # Second call — should auto-execute (session trust)
                AIMessage(content="", tool_calls=[{"id": "c2", "name": "deploy_tool", "args": {"env": "prod"}}]),
                AIMessage(content="Deployed to prod"),
            ],
        )

        # First invocation — triggers interrupt
        config = {"configurable": {"thread_id": "t-trust"}}
        harness.invoke({"messages": [HumanMessage(content="deploy staging")], "session_trust": []}, config)
        # Approve first
        result1 = harness.invoke(Command(resume="yes"), config)
        assert "deploy:staging" in call_log

        # Get session_trust from state
        state = harness.get_state(config)
        trust = state.values.get("session_trust", [])

        # Second invocation with trust — should NOT interrupt
        config2 = {"configurable": {"thread_id": "t-trust2"}}
        result2 = harness.invoke(
            {"messages": [HumanMessage(content="deploy prod")], "session_trust": trust},
            config2,
        )
        assert "deploy:prod" in call_log
        assert result2["messages"][-1].content == "Deployed to prod"

    def test_audit_log_approval_requested(self):
        """Input: WRITE tool triggers interrupt
        Expected: approval_requested event in logs (WARNING level)
        Why: Task 11 — audit trail for every approval gate."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission
        from agent.logging import setup_logging

        output = io.StringIO()
        setup_logging(level="debug", format="json", output=output)

        @tool
        def write_op(x: str) -> str:
            """Write operation."""
            return "done"

        registry = ToolRegistry()
        registry.register("write_op", ToolPermission.WRITE, write_op)

        harness = AgentHarness(
            _make_config(tools=["write_op"], permission_level="write"),
            tool_registry=registry,
            llm_responses=[
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "write_op", "args": {"x": "test"}}]),
            ],
        )

        config = {"configurable": {"thread_id": "t-audit-req"}}
        harness.invoke({"messages": [HumanMessage(content="go")], "session_trust": []}, config)

        logs = output.getvalue()
        events = [json.loads(l) for l in logs.strip().splitlines() if l.strip()]
        event_names = [e.get("event") for e in events]
        assert "approval_requested" in event_names

    def test_audit_log_approved_and_session_trust(self):
        """Input: WRITE approved, then same WRITE auto-executes
        Expected: approved + session_trust events in logs
        Why: Task 11 — full audit trail."""
        from agent.harness import AgentHarness
        from agent.tools.base import ToolRegistry, ToolPermission
        from agent.logging import setup_logging

        output = io.StringIO()
        setup_logging(level="debug", format="json", output=output)

        @tool
        def write_op2(x: str) -> str:
            """Write operation."""
            return "done"

        registry = ToolRegistry()
        registry.register("write_op2", ToolPermission.WRITE, write_op2)

        harness = AgentHarness(
            _make_config(tools=["write_op2"], permission_level="write"),
            tool_registry=registry,
            llm_responses=[
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "write_op2", "args": {"x": "a"}}]),
                AIMessage(content="first done"),
                AIMessage(content="", tool_calls=[{"id": "c2", "name": "write_op2", "args": {"x": "b"}}]),
                AIMessage(content="second done"),
            ],
        )

        # First — approve
        config = {"configurable": {"thread_id": "t-audit-trust"}}
        harness.invoke({"messages": [HumanMessage(content="go")], "session_trust": []}, config)
        result1 = harness.invoke(Command(resume="yes"), config)

        # Second — uses session trust
        state = harness.get_state(config)
        trust = state.values.get("session_trust", [])
        config2 = {"configurable": {"thread_id": "t-audit-trust2"}}
        result2 = harness.invoke(
            {"messages": [HumanMessage(content="again")], "session_trust": trust},
            config2,
        )

        logs = output.getvalue()
        events = [json.loads(l) for l in logs.strip().splitlines() if l.strip()]
        event_names = [e.get("event") for e in events]
        assert "approved" in event_names
        assert "session_trust" in event_names
