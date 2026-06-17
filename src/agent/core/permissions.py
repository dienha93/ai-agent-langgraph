"""Tool permission model and session trust."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent.tools.base import ToolPermission

if TYPE_CHECKING:
    from agent.core.logging import AgentLogger


class PermissionManager:
    """Tracks which tools require approval and session-level trust grants.

    Emits structured audit logs via AgentLogger when provided.
    """

    def __init__(self, logger: AgentLogger | None = None) -> None:
        self._trusted: set[str] = set()
        self._log = logger

    def requires_approval(self, tool_name: str, permission: ToolPermission) -> bool:
        """Return True if the tool needs human approval before execution."""
        if permission == ToolPermission.READ:
            return False
        return tool_name not in self._trusted

    def on_tool_calling(self, tool_name: str, args: dict, permission: ToolPermission) -> None:
        """Log that the LLM decided to call a tool."""
        if self._log:
            self._log.tool_calling(tool_name, args, permission.value)

    def on_approval_requested(self, tool_name: str, args: dict) -> None:
        """Log that a WRITE tool is waiting for human approval."""
        if self._log:
            self._log.approval_requested(tool_name, args)

    def on_approved(self, tool_name: str) -> None:
        """Log approval and grant session trust."""
        self.grant_session_trust(tool_name)
        if self._log:
            self._log.approved(tool_name)

    def on_rejected(self, tool_name: str) -> None:
        """Log rejection."""
        if self._log:
            self._log.rejected(tool_name)

    def on_session_trust(self, tool_name: str) -> None:
        """Log that a tool was auto-approved via session trust."""
        if self._log:
            self._log.session_trust(tool_name)

    def on_tool_result(self, tool_name: str, result: str, duration_ms: float = 0) -> None:
        """Log the tool result."""
        if self._log:
            self._log.tool_result(tool_name, result, duration_ms)

    def grant_session_trust(self, tool_name: str) -> None:
        """Mark a tool as trusted for the rest of this session."""
        self._trusted.add(tool_name)

    def reset(self) -> None:
        """Clear all session trust (call at session end)."""
        self._trusted.clear()
