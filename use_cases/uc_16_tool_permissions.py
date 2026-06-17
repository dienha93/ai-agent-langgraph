"""Use Case 16: Tool Permission Enforcement.

Demonstrates:
- READ tools execute automatically when called by the agent
- WRITE tools trigger interrupt() and wait for human approval
- Session trust: once approved, same WRITE tool auto-executes

Uses a simulated tool-calling LLM (no real API) to control which tool is called.
"""

from typing import Annotated, Literal

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from typing_extensions import TypedDict

from agent.tools.base import ToolPermission, ToolRegistry
from agent.permissions import PermissionManager


# --- Tools ---

call_log: list[str] = []


@tool
def read_logs(service: str) -> str:
    """Read logs for a service (READ — auto-executes)."""
    call_log.append(f"read_logs:{service}")
    return f"Logs for {service}: no errors found"


@tool
def restart_service(service: str) -> str:
    """Restart a service (WRITE — requires approval)."""
    call_log.append(f"restart_service:{service}")
    return f"Service {service} restarted"


# --- Registry ---

def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("read_logs", ToolPermission.READ, read_logs)
    registry.register("restart_service", ToolPermission.WRITE, restart_service)
    return registry


# --- Graph with permission-aware tool execution ---

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    session_trust: list[str]


def build_permission_graph(tool_call_sequence: list[dict | None], registry: ToolRegistry):
    """Build a graph that enforces permissions before executing tools."""
    pm = PermissionManager()
    call_index = {"i": 0}

    def agent_node(state: AgentState) -> dict:
        idx = call_index["i"]
        call_index["i"] += 1
        if idx < len(tool_call_sequence) and tool_call_sequence[idx] is not None:
            tc = tool_call_sequence[idx]
            return {"messages": [AIMessage(
                content="",
                tool_calls=[{"id": f"call_{idx}", "name": tc["name"], "args": tc["args"]}],
            )]}
        tool_results = [m.content for m in state["messages"] if isinstance(m, ToolMessage)]
        return {"messages": [AIMessage(content=f"Done: {'; '.join(tool_results)}")]}

    def tool_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        results = []
        for tc in last.tool_calls:
            name = tc["name"]
            permission = registry.get_permission(name)

            # Restore session trust from state
            for trusted in state.get("session_trust", []):
                pm.grant_session_trust(trusted)

            if pm.requires_approval(name, permission):
                answer = interrupt(f"Approve '{name}'? (yes/no)")
                if answer.lower() != "yes":
                    results.append(ToolMessage(content="Skipped", tool_call_id=tc["id"]))
                    continue
                pm.grant_session_trust(name)

            fn = registry.get_by_names([name])[0]
            output = fn.invoke(tc["args"])
            results.append(ToolMessage(content=output, tool_call_id=tc["id"]))

        trusted = list(pm._trusted)
        return {"messages": results, "session_trust": trusted}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=InMemorySaver())
