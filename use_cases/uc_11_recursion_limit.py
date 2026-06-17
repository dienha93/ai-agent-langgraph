"""Use Case 11: Recursion Limit & RemainingSteps.

Demonstrates:
- Setting recursion_limit to cap graph execution steps
- GraphRecursionError when limit exceeded
- RemainingSteps managed value for proactive handling
- Graceful degradation before hitting the limit
"""

from typing import Annotated, Literal

from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, START, END
from langgraph.managed import RemainingSteps
from typing_extensions import TypedDict


# --- Example 1: Infinite loop caught by recursion limit ---

class InfiniteState(TypedDict):
    count: int


def always_loop(state: InfiniteState) -> dict:
    return {"count": state["count"] + 1}


def always_continue(state: InfiniteState) -> Literal["loop", "__end__"]:
    return "loop"


def build_infinite_graph():
    builder = StateGraph(InfiniteState)
    builder.add_node("loop", always_loop)
    builder.add_edge(START, "loop")
    builder.add_conditional_edges("loop", always_continue)
    return builder.compile()


# --- Example 2: Proactive handling with RemainingSteps ---

class SmartState(TypedDict):
    value: int
    status: str
    remaining_steps: RemainingSteps


def smart_step(state: SmartState) -> dict:
    remaining = state["remaining_steps"]
    if remaining <= 2:
        return {"value": state["value"], "status": "graceful_exit"}
    return {"value": state["value"] + 1, "status": "running"}


def smart_route(state: SmartState) -> Literal["smart_step", "__end__"]:
    if state["status"] == "graceful_exit":
        return "__end__"
    return "smart_step"


def build_smart_graph():
    builder = StateGraph(SmartState)
    builder.add_node("smart_step", smart_step)
    builder.add_edge(START, "smart_step")
    builder.add_conditional_edges("smart_step", smart_route)
    return builder.compile()
