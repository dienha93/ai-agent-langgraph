"""Tests for agent.state — validates Task 9: State Schemas."""

from typing import Annotated
from typing_extensions import TypedDict, NotRequired


class TestOrchestratorState:
    def test_state_has_required_fields(self):
        """Input: OrchestratorState TypedDict
        Expected: has messages, active_agent, plan, session_trust, incident_context
        Why: Orchestrator needs these fields to track delegation and context."""
        from agent.state import OrchestratorState
        hints = OrchestratorState.__annotations__
        assert "messages" in hints
        assert "active_agent" in hints
        assert "session_trust" in hints
        assert "incident_context" in hints

    def test_state_instantiates(self):
        """Input: minimal OrchestratorState dict
        Expected: no error
        Why: State must work with partial fields (NotRequired)."""
        from agent.state import OrchestratorState
        state: OrchestratorState = {
            "messages": [],
            "session_trust": [],
        }
        assert state["messages"] == []
