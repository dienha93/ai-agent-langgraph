"""Tests for agent.permissions — validates Task 5: Permission Model."""

import io
import json
import pytest


class TestPermissionManager:
    def test_read_tool_no_approval(self):
        from agent.permissions import PermissionManager
        from agent.tools.base import ToolPermission

        pm = PermissionManager()
        assert pm.requires_approval("search_web", ToolPermission.READ) is False

    def test_write_tool_requires_approval(self):
        from agent.permissions import PermissionManager
        from agent.tools.base import ToolPermission

        pm = PermissionManager()
        assert pm.requires_approval("restart_dag", ToolPermission.WRITE) is True

    def test_session_trust_skips_approval(self):
        from agent.permissions import PermissionManager
        from agent.tools.base import ToolPermission

        pm = PermissionManager()
        pm.grant_session_trust("restart_dag")
        assert pm.requires_approval("restart_dag", ToolPermission.WRITE) is False

    def test_trust_is_per_tool(self):
        from agent.permissions import PermissionManager
        from agent.tools.base import ToolPermission

        pm = PermissionManager()
        pm.grant_session_trust("tool_a")
        assert pm.requires_approval("tool_a", ToolPermission.WRITE) is False
        assert pm.requires_approval("tool_b", ToolPermission.WRITE) is True

    def test_reset_clears_trust(self):
        from agent.permissions import PermissionManager
        from agent.tools.base import ToolPermission

        pm = PermissionManager()
        pm.grant_session_trust("tool_a")
        pm.reset()
        assert pm.requires_approval("tool_a", ToolPermission.WRITE) is True


class TestPermissionManagerWithLogger:
    """PermissionManager emits audit logs via AgentLogger when provided."""

    def _setup(self):
        from agent.logging import AgentLogger, setup_logging
        from agent.permissions import PermissionManager
        from agent.tools.base import ToolPermission

        output = io.StringIO()
        setup_logging(level="debug", format="json", output=output)
        logger = AgentLogger(agent_name="executor", thread_id="t-1")
        pm = PermissionManager(logger=logger)
        return pm, output, ToolPermission

    def test_on_tool_calling_logs(self):
        """Input: pm.on_tool_calling("restart_dag", {"dag_id": "etl"}, WRITE)
        Expected: JSON log with event=tool_calling, tool=restart_dag, permission=write
        Why: Every tool invocation must be auditable."""
        pm, output, TP = self._setup()
        pm.on_tool_calling("restart_dag", {"dag_id": "etl"}, TP.WRITE)
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "tool_calling"
        assert data["tool"] == "restart_dag"
        assert data["permission"] == "write"

    def test_on_approval_requested_logs_warning(self):
        """Input: pm.on_approval_requested("restart_dag", {"dag_id": "etl"})
        Expected: JSON log with event=approval_requested, level=warning
        Why: Approval gates are security-relevant — logged at WARNING."""
        pm, output, TP = self._setup()
        pm.on_approval_requested("restart_dag", {"dag_id": "etl"})
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "approval_requested"
        assert data["level"] == "warning"

    def test_on_approved_logs_and_grants_trust(self):
        """Input: pm.on_approved("restart_dag")
        Expected: JSON log with event=approved AND session trust granted
        Why: Approval must be logged AND trust must be set in one atomic call."""
        pm, output, TP = self._setup()
        pm.on_approved("restart_dag")
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "approved"
        assert pm.requires_approval("restart_dag", TP.WRITE) is False

    def test_on_rejected_logs_warning(self):
        """Input: pm.on_rejected("restart_dag")
        Expected: JSON log with event=rejected, level=warning
        Why: Rejections are security-relevant — logged at WARNING."""
        pm, output, TP = self._setup()
        pm.on_rejected("restart_dag")
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "rejected"
        assert data["level"] == "warning"

    def test_on_session_trust_logs(self):
        """Input: pm.on_session_trust("restart_dag")
        Expected: JSON log with event=session_trust
        Why: Auto-approvals via session trust must be auditable."""
        pm, output, TP = self._setup()
        pm.on_session_trust("restart_dag")
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "session_trust"

    def test_no_logger_no_error(self):
        """Input: PermissionManager() with no logger, call all on_* methods
        Expected: no exception raised
        Why: Logger is optional — agents without logging must still work."""
        from agent.permissions import PermissionManager
        from agent.tools.base import ToolPermission

        pm = PermissionManager()  # no logger
        pm.on_tool_calling("tool", {}, ToolPermission.READ)
        pm.on_approval_requested("tool", {})
        pm.on_approved("tool")
        pm.on_rejected("tool")
        pm.on_session_trust("tool")
        pm.on_tool_result("tool", "result")
