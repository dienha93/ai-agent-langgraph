"""Use Case 14: Multi-Agent Handoffs — agents delegating to each other.

Demonstrates:
- Multiple agents as nodes in a single graph
- Handoff via Command(goto=agent_name) from within agent logic
- active_agent state variable for routing
- Orchestrator pattern: supervisor decides which agent handles next
"""

from typing import Annotated, Literal

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command
from langchain_core.messages import AIMessage, HumanMessage, AnyMessage
from typing_extensions import TypedDict, NotRequired


class MultiAgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    active_agent: NotRequired[str]
    task: str
    result: NotRequired[str]


# --- Supervisor (orchestrator) ---

def supervisor(state: MultiAgentState) -> Command[Literal["researcher", "writer", "__end__"]]:
    """Supervisor decides which agent to delegate to based on task."""
    task = state.get("task", "")
    result = state.get("result", "")

    if result:
        # Work is done
        return Command(
            update={"messages": [AIMessage(content=f"Final: {result}")]},
            goto=END,
        )
    if "research" in task.lower() or "find" in task.lower():
        return Command(update={"active_agent": "researcher"}, goto="researcher")
    return Command(update={"active_agent": "writer"}, goto="writer")


# --- Agents ---

def researcher(state: MultiAgentState) -> Command[Literal["supervisor"]]:
    """Research agent — finds information and hands back to supervisor."""
    findings = f"Research findings for: {state['task']}"
    return Command(
        update={
            "messages": [AIMessage(content=findings)],
            "result": findings,
            "active_agent": "supervisor",
        },
        goto="supervisor",
    )


def writer(state: MultiAgentState) -> Command[Literal["supervisor"]]:
    """Writer agent — produces content and hands back to supervisor."""
    content = f"Written content for: {state['task']}"
    return Command(
        update={
            "messages": [AIMessage(content=content)],
            "result": content,
            "active_agent": "supervisor",
        },
        goto="supervisor",
    )


def build_multi_agent_graph():
    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", supervisor)
    builder.add_node("researcher", researcher)
    builder.add_node("writer", writer)
    builder.add_edge(START, "supervisor")
    return builder.compile()
