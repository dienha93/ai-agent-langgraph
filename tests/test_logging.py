"""Tests for agent.logging — validates Task 3: Structured Logging.

Tests read expected log level and format from config.test.toml via test_config fixture.
"""

import io
import json


class TestStructuredLogging:
    """JSON log output should have required fields."""

    def test_json_format_has_required_fields(self):
        """Input: setup_logging(format="json") → logger.info("tool_called", tool="search_web")
        Expected: JSON with timestamp, level, agent, event, tool
        Why: structlog JSONRenderer serializes all bound context + event into one JSON line."""
        from agent.logging import get_logger, setup_logging

        output = io.StringIO()
        setup_logging(level="info", format="json", output=output)
        logger = get_logger("researcher")
        logger.info("tool_called", tool="search_web")

        data = json.loads(output.getvalue().strip())
        assert "timestamp" in data
        assert data["level"] == "info"
        assert data["agent"] == "researcher"
        assert data["event"] == "tool_called"
        assert data["tool"] == "search_web"

    def test_agent_name_bound(self):
        """Input: get_logger("diagnostics").info("started")
        Expected: data["agent"] == "diagnostics"
        Why: get_logger() calls .bind(agent=name) — carried through all log calls."""
        from agent.logging import get_logger, setup_logging

        output = io.StringIO()
        setup_logging(level="info", format="json", output=output)
        logger = get_logger("diagnostics")
        logger.info("started")

        data = json.loads(output.getvalue().strip())
        assert data["agent"] == "diagnostics"

    def test_additional_context_included(self):
        """Input: get_logger("executor", thread_id="t-123").info("action", action="restart")
        Expected: JSON has thread_id="t-123" and action="restart"
        Why: Both init-bound context and per-call kwargs merge into the event dict."""
        from agent.logging import get_logger, setup_logging

        output = io.StringIO()
        setup_logging(level="info", format="json", output=output)
        logger = get_logger("executor", thread_id="t-123")
        logger.info("action", action="restart")

        data = json.loads(output.getvalue().strip())
        assert data["thread_id"] == "t-123"
        assert data["action"] == "restart"


class TestLogLevelFiltering:
    """Log level should filter messages below threshold."""

    def test_debug_hidden_at_info_level(self, test_config):
        """Input: setup_logging(level=test_config level) → logger.debug("msg")
        Expected: output is empty (debug filtered at info level)
        Why: make_filtering_bound_logger(INFO) drops messages below INFO."""
        from agent.logging import get_logger, setup_logging

        output = io.StringIO()
        setup_logging(level=test_config["logging"]["level"], format="json", output=output)
        logger = get_logger("test")
        logger.debug("should_not_appear")

        assert output.getvalue() == ""

    def test_debug_shown_at_debug_level(self):
        """Input: setup_logging(level="debug") → logger.debug("msg")
        Expected: output contains "should_appear"
        Why: At DEBUG level, all messages pass through."""
        from agent.logging import get_logger, setup_logging

        output = io.StringIO()
        setup_logging(level="debug", format="json", output=output)
        logger = get_logger("test")
        logger.debug("should_appear")

        assert "should_appear" in output.getvalue()


class TestConsoleFormat:
    """Console format should produce human-readable (non-JSON) output."""

    def test_console_format_not_json(self, test_config):
        """Input: setup_logging(format=test_config format) → logger.info("hello")
        Expected: output is not valid JSON, contains "hello"
        Why: ConsoleRenderer produces timestamp [level] event key=value — not machine-parseable.
        Note: test_config format is 'console', so this validates the default format."""
        from agent.logging import get_logger, setup_logging

        output = io.StringIO()
        setup_logging(level="info", format=test_config["logging"]["format"], output=output)
        logger = get_logger("test")
        logger.info("hello")

        line = output.getvalue()
        try:
            json.loads(line)
            is_json = True
        except json.JSONDecodeError:
            is_json = False
        assert not is_json
        assert "hello" in line


class TestAgentLogger:
    """AgentLogger emits standardized audit events for every agent action."""

    def _setup(self) -> tuple:
        from agent.logging import AgentLogger, setup_logging
        output = io.StringIO()
        setup_logging(level="debug", format="json", output=output)
        logger = AgentLogger(agent_name="executor", thread_id="t-123")
        return logger, output

    def test_thinking_event(self):
        """Input: logger.thinking("deciding next step")
        Expected: JSON with event=thinking, agent=executor, thread_id=t-123
        Why: LLM reasoning must be logged so developers can trace decision path."""
        logger, output = self._setup()
        logger.thinking("deciding next step")
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "thinking"
        assert data["agent"] == "executor"
        assert data["thread_id"] == "t-123"
        assert data["message"] == "deciding next step"

    def test_tool_calling_event(self):
        """Input: logger.tool_calling("restart_dag", {"dag_id": "etl"}, "write")
        Expected: JSON with event=tool_calling, tool=restart_dag, permission=write
        Why: Every tool invocation must be auditable — who called what with which args."""
        logger, output = self._setup()
        logger.tool_calling("restart_dag", {"dag_id": "etl"}, "write")
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "tool_calling"
        assert data["tool"] == "restart_dag"
        assert data["permission"] == "write"
        assert data["args"] == {"dag_id": "etl"}

    def test_approval_requested_event(self):
        """Input: logger.approval_requested("restart_dag", {"dag_id": "etl"})
        Expected: JSON with event=approval_requested, level=warning
        Why: Approval gates must be logged at WARNING level — they require human action."""
        logger, output = self._setup()
        logger.approval_requested("restart_dag", {"dag_id": "etl"})
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "approval_requested"
        assert data["level"] == "warning"
        assert data["tool"] == "restart_dag"

    def test_approved_event(self):
        """Input: logger.approved("restart_dag")
        Expected: JSON with event=approved
        Why: Human approval decisions must be in the audit trail."""
        logger, output = self._setup()
        logger.approved("restart_dag")
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "approved"
        assert data["tool"] == "restart_dag"

    def test_rejected_event(self):
        """Input: logger.rejected("restart_dag")
        Expected: JSON with event=rejected, level=warning
        Why: Rejections are security-relevant — must be audited."""
        logger, output = self._setup()
        logger.rejected("restart_dag")
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "rejected"
        assert data["level"] == "warning"

    def test_tool_result_truncated(self):
        """Input: logger.tool_result("get_logs", "x" * 500)
        Expected: result field truncated to 200 chars
        Why: Tool results can be huge — truncate to avoid log bloat."""
        logger, output = self._setup()
        logger.tool_result("get_logs", "x" * 500)
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "tool_result"
        assert len(data["result"]) == 200

    def test_session_trust_event(self):
        """Input: logger.session_trust("restart_dag")
        Expected: JSON with event=session_trust
        Why: Auto-approvals via session trust must be auditable."""
        logger, output = self._setup()
        logger.session_trust("restart_dag")
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "session_trust"

    def test_error_event(self):
        """Input: logger.error("connection failed", exc=ValueError("timeout"))
        Expected: JSON with event=error, level=error, exc contains message
        Why: Errors must be logged with exception details for debugging."""
        logger, output = self._setup()
        logger.error("connection failed", exc=ValueError("timeout"))
        data = json.loads(output.getvalue().strip())
        assert data["event"] == "error"
        assert data["level"] == "error"
        assert "timeout" in data["exc"]
