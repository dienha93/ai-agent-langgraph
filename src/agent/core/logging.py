"""Structured logging with pluggable backends via LoggingProvider interface."""

from __future__ import annotations

import io
import logging
import sys
from typing import Any, TextIO

import structlog

from agent.core.interfaces import LoggingProvider


# --- Logging Backend Implementations ---

class StructlogConsoleProvider(LoggingProvider):
    """Structlog with console renderer."""

    def setup(self, level: str = "info", format: str = "console", output: TextIO | None = None) -> None:
        log_level = getattr(logging, level.upper(), logging.INFO)
        stream = output or sys.stdout

        shared_processors: list[Any] = [
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
        ]

        if format == "json":
            renderer = structlog.processors.JSONRenderer()
        else:
            renderer = structlog.dev.ConsoleRenderer(colors=False)

        structlog.configure(
            processors=shared_processors + [
                structlog.stdlib.PositionalArgumentsFormatter(),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                renderer,
            ],
            wrapper_class=structlog.make_filtering_bound_logger(log_level),
            logger_factory=structlog.PrintLoggerFactory(file=stream),
            cache_logger_on_first_use=False,
        )

        logging.basicConfig(format="%(message)s", stream=stream, level=log_level, force=True)
        logging.getLogger().handlers = [logging.StreamHandler(stream)]
        logging.getLogger().handlers[0].setFormatter(
            structlog.stdlib.ProcessorFormatter(
                processors=[
                    structlog.stdlib.add_log_level,
                    structlog.processors.TimeStamper(fmt="iso"),
                    renderer,
                ],
            )
        )

    def get_logger(self, name: str, **context) -> Any:
        return structlog.get_logger().bind(agent=name, **context)


class JsonFileProvider(LoggingProvider):
    """JSON file logging for production/audit."""

    def __init__(self, log_file: str = "logs/agent.jsonl"):
        self._log_file = log_file

    def setup(self, level: str = "info", format: str = "json", output: TextIO | None = None) -> None:
        from pathlib import Path
        Path(self._log_file).parent.mkdir(parents=True, exist_ok=True)
        stream = open(self._log_file, "a", encoding="utf-8")
        # Reuse structlog with JSON renderer to file
        StructlogConsoleProvider().setup(level=level, format="json", output=stream)

    def get_logger(self, name: str, **context) -> Any:
        return structlog.get_logger().bind(agent=name, **context)


# Registry
LOGGING_PROVIDERS: dict[str, type[LoggingProvider]] = {
    "structlog": StructlogConsoleProvider,
    "json_file": JsonFileProvider,
}


# --- Public API (backward compatible) ---

def setup_logging(level: str = "info", format: str = "console", output: TextIO | None = None, provider: str = "structlog") -> None:
    """Configure logging. Call once at app startup."""
    cls = LOGGING_PROVIDERS.get(provider, StructlogConsoleProvider)
    cls().setup(level=level, format=format, output=output)


def _open_subagent_log() -> io.TextIOWrapper:
    """Open a timestamped log file under logs/ for sub-agent activity."""
    from pathlib import Path
    from datetime import datetime

    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = logs_dir / f"subagent_{ts}.log"
    return open(path, "w", encoding="utf-8")


def get_logger(agent_name: str, **context: Any) -> structlog.BoundLogger:
    """Return a structlog logger bound with agent name and optional context.

    Args:
        agent_name: Name of the agent (e.g., "researcher", "executor").
        **context: Additional key-value pairs to bind (e.g., thread_id="abc").
    """
    return structlog.get_logger().bind(agent=agent_name, **context)


class AgentLogger:
    """Structured audit logger for agent actions.

    Emits standardized log events for every agent action so that:
    - Developers can observe agent reasoning in real-time
    - Audit trails capture who did what, when, and why

    Standard event types:
        thinking       — LLM is reasoning (before tool call decision)
        tool_calling   — LLM decided to call a tool
        tool_result    — Tool returned a result
        approval_requested — WRITE tool paused for human approval
        approved       — Human approved a WRITE tool
        rejected       — Human rejected a WRITE tool
        session_trust  — Tool auto-approved via session trust
        completed      — Agent finished its task
        error          — An error occurred
    """

    def __init__(self, agent_name: str, thread_id: str = "") -> None:
        self._log = get_logger(agent_name, thread_id=thread_id)

    def thinking(self, message: str, **kw: Any) -> None:
        """LLM is reasoning — deciding what to do next."""
        self._log.debug("thinking", message=message, **kw)

    def tool_calling(self, tool_name: str, args: dict, permission: str, **kw: Any) -> None:
        """LLM decided to call a tool."""
        self._log.info("tool_calling", tool=tool_name, args=args, permission=permission, **kw)

    def tool_result(self, tool_name: str, result: str, duration_ms: float = 0, **kw: Any) -> None:
        """Tool returned a result."""
        self._log.debug("tool_result", tool=tool_name, result=result[:200], duration_ms=duration_ms, **kw)

    def approval_requested(self, tool_name: str, args: dict, **kw: Any) -> None:
        """WRITE tool paused — waiting for human approval."""
        self._log.warning("approval_requested", tool=tool_name, args=args, **kw)

    def approved(self, tool_name: str, **kw: Any) -> None:
        """Human approved a WRITE tool action."""
        self._log.info("approved", tool=tool_name, **kw)

    def rejected(self, tool_name: str, **kw: Any) -> None:
        """Human rejected a WRITE tool action."""
        self._log.warning("rejected", tool=tool_name, **kw)

    def session_trust(self, tool_name: str, **kw: Any) -> None:
        """Tool auto-approved via session trust (no prompt needed)."""
        self._log.debug("session_trust", tool=tool_name, **kw)

    def skill_activated(self, skill_name: str, **kw: Any) -> None:
        """Agent loaded a skill to solve the current problem."""
        self._log.info("skill_activated", skill=skill_name, **kw)

    def completed(self, summary: str, **kw: Any) -> None:
        """Agent finished its task."""
        self._log.info("completed", summary=summary[:200], **kw)

    def error(self, message: str, exc: Exception | None = None, **kw: Any) -> None:
        """An error occurred during agent execution."""
        self._log.error("error", message=message, exc=str(exc) if exc else None, **kw)
