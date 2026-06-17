"""Use Case 2: Conditional Edges — routing based on state.

Demonstrates:
- add_conditional_edges with a routing function
- Routing to different nodes based on state values
- Conditional entry points (routing from START)
- Multiple outgoing edges (parallel execution)
"""

from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


# --- Example 1: Simple router (classify → route to handler) ---

class TicketState(TypedDict):
    issue: str
    category: str
    response: str


def classify(state: TicketState) -> dict:
    issue = state["issue"].lower()
    if "password" in issue or "login" in issue:
        return {"category": "auth"}
    elif "slow" in issue or "timeout" in issue:
        return {"category": "performance"}
    else:
        return {"category": "general"}


def route_by_category(state: TicketState) -> Literal["handle_auth", "handle_perf", "handle_general"]:
    mapping = {"auth": "handle_auth", "performance": "handle_perf"}
    return mapping.get(state["category"], "handle_general")


def handle_auth(state: TicketState) -> dict:
    return {"response": "Reset your password at /reset"}


def handle_perf(state: TicketState) -> dict:
    return {"response": "Check system metrics and increase resources"}


def handle_general(state: TicketState) -> dict:
    return {"response": "Please contact support@example.com"}


def build_ticket_router():
    builder = StateGraph(TicketState)
    builder.add_node("classify", classify)
    builder.add_node("handle_auth", handle_auth)
    builder.add_node("handle_perf", handle_perf)
    builder.add_node("handle_general", handle_general)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_by_category)
    builder.add_edge("handle_auth", END)
    builder.add_edge("handle_perf", END)
    builder.add_edge("handle_general", END)

    return builder.compile()


# --- Example 2: Conditional entry point ---

class RequestState(TypedDict):
    method: str
    body: str
    result: str


def route_entry(state: RequestState) -> Literal["handle_get", "handle_post"]:
    return "handle_get" if state["method"] == "GET" else "handle_post"


def handle_get(state: RequestState) -> dict:
    return {"result": "GET response"}


def handle_post(state: RequestState) -> dict:
    return {"result": f"POST received: {state['body']}"}


def build_entry_router():
    builder = StateGraph(RequestState)
    builder.add_node("handle_get", handle_get)
    builder.add_node("handle_post", handle_post)

    builder.add_conditional_edges(START, route_entry)
    builder.add_edge("handle_get", END)
    builder.add_edge("handle_post", END)

    return builder.compile()


# --- Example 3: Loop with exit condition ---

class LoopState(TypedDict):
    value: int
    iterations: int


def step(state: LoopState) -> dict:
    return {"value": state["value"] + 1, "iterations": state["iterations"] + 1}


def should_continue(state: LoopState) -> Literal["step", "__end__"]:
    return "step" if state["value"] < 5 else "__end__"


def build_loop_graph():
    builder = StateGraph(LoopState)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    builder.add_conditional_edges("step", should_continue)
    return builder.compile()
