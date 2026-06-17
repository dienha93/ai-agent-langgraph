"""Tests for Use Case 16: Tool Permission Enforcement.

Verifies:
- READ tool is called automatically (no interrupt)
- WRITE tool triggers interrupt and waits for approval
- Approving WRITE tool causes it to execute
- Rejecting WRITE tool skips it
- Session trust: second WRITE call auto-executes after first approval
"""

import pytest
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from use_cases.uc_16_tool_permissions import (
    build_registry,
    build_permission_graph,
    call_log,
)


@pytest.fixture(autouse=True)
def clear_call_log():
    """Reset call_log before each test."""
    call_log.clear()
    yield
    call_log.clear()


class TestReadToolAutoExecutes:
    def test_read_tool_called_without_approval(self):
        """Input: agent calls read_logs (READ permission)
        Expected: tool executes immediately, no interrupt, call_log contains 'read_logs:airflow'
        Why: READ tools never require approval — they auto-execute."""
        registry = build_registry()
        graph = build_permission_graph(
            [{"name": "read_logs", "args": {"service": "airflow"}}, None],
            registry,
        )
        config = {"configurable": {"thread_id": "t-read"}}
        result = graph.invoke({"messages": [HumanMessage(content="check logs")], "session_trust": []}, config)

        assert "read_logs:airflow" in call_log
        assert "no errors found" in result["messages"][-1].content


class TestWriteToolRequiresApproval:
    def test_write_tool_triggers_interrupt(self):
        """Input: agent calls restart_service (WRITE permission)
        Expected: graph pauses at interrupt, tool NOT yet called
        Why: WRITE tools must wait for human approval before executing."""
        registry = build_registry()
        graph = build_permission_graph(
            [{"name": "restart_service", "args": {"service": "airflow"}}, None],
            registry,
        )
        config = {"configurable": {"thread_id": "t-write-pause"}}
        graph.invoke({"messages": [HumanMessage(content="restart")], "session_trust": []}, config)

        # Tool should NOT have been called yet
        assert "restart_service:airflow" not in call_log
        # Graph should be paused
        state = graph.get_state(config)
        assert state.next == ("tools",)

    def test_write_tool_executes_after_approval(self):
        """Input: agent calls restart_service → user approves with 'yes'
        Expected: tool executes, call_log contains 'restart_service:airflow'
        Why: Approval via Command(resume='yes') unblocks the interrupt and runs the tool."""
        registry = build_registry()
        graph = build_permission_graph(
            [{"name": "restart_service", "args": {"service": "airflow"}}, None],
            registry,
        )
        config = {"configurable": {"thread_id": "t-write-approve"}}
        graph.invoke({"messages": [HumanMessage(content="restart")], "session_trust": []}, config)
        result = graph.invoke(Command(resume="yes"), config)

        assert "restart_service:airflow" in call_log
        assert "restarted" in result["messages"][-1].content

    def test_write_tool_skipped_on_rejection(self):
        """Input: agent calls restart_service → user rejects with 'no'
        Expected: tool NOT called, result contains 'Skipped'
        Why: Rejection via Command(resume='no') skips the tool entirely."""
        registry = build_registry()
        graph = build_permission_graph(
            [{"name": "restart_service", "args": {"service": "airflow"}}, None],
            registry,
        )
        config = {"configurable": {"thread_id": "t-write-reject"}}
        graph.invoke({"messages": [HumanMessage(content="restart")], "session_trust": []}, config)
        result = graph.invoke(Command(resume="no"), config)

        assert "restart_service:airflow" not in call_log
        assert "Skipped" in str(result["messages"])


class TestSessionTrust:
    def test_second_write_auto_executes_after_first_approval(self):
        """Input: agent calls restart_service twice → user approves first call
        Expected: second call auto-executes without interrupt
        Why: Session trust granted on first approval skips approval for same tool."""
        registry = build_registry()
        graph = build_permission_graph(
            [
                {"name": "restart_service", "args": {"service": "airflow"}},
                {"name": "restart_service", "args": {"service": "spark"}},
                None,
            ],
            registry,
        )
        config = {"configurable": {"thread_id": "t-session-trust"}}

        # First call — triggers interrupt
        graph.invoke({"messages": [HumanMessage(content="restart both")], "session_trust": []}, config)
        # Approve first call — grants session trust
        result = graph.invoke(Command(resume="yes"), config)

        # Both services should have been restarted
        assert "restart_service:airflow" in call_log
        assert "restart_service:spark" in call_log
        assert "restarted" in result["messages"][-1].content
