"""LangGraph state schemas."""

from __future__ import annotations

from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from langgraph.managed import RemainingSteps
from typing_extensions import TypedDict, NotRequired


class OrchestratorState(TypedDict):
    """Main orchestrator graph state.

    messages:         conversation history (add_messages reducer)
    active_agent:     name of currently delegated agent
    session_trust:    tool categories approved this session (no re-approval needed)
    incident_context: past incident resolution injected at entry (skips research)
    replan_count:     number of replan attempts (max 2, then escalate)
    remaining_steps:  managed value — auto-tracks remaining steps before recursion limit
    """
    messages: Annotated[list[AnyMessage], add_messages]
    session_trust: NotRequired[list[str]]
    active_agent: NotRequired[str]
    incident_context: NotRequired[dict]
    replan_count: NotRequired[int]
    remaining_steps: RemainingSteps
