"""Use Case 1: Basic StateGraph — nodes, edges, state, compile, invoke.

Demonstrates:
- Defining state with TypedDict and reducers
- Adding nodes (plain functions)
- Adding edges (START → node → node → END)
- Compiling and invoking the graph
- Using MessagesState for chat-like state
"""

from typing import Annotated
from operator import add

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END, MessagesState


# --- Example 1: Simple counter graph with reducer ---

class CounterState(TypedDict):
    count: int
    steps: Annotated[list[str], add]  # Reducer: append lists


def increment(state: CounterState) -> dict:
    return {"count": state["count"] + 1, "steps": ["increment"]}


def double(state: CounterState) -> dict:
    return {"count": state["count"] * 2, "steps": ["double"]}


def build_counter_graph():
    builder = StateGraph(CounterState)
    builder.add_node("increment", increment)
    builder.add_node("double", double)
    builder.add_edge(START, "increment")
    builder.add_edge("increment", "double")
    builder.add_edge("double", END)
    return builder.compile()


# --- Example 2: MessagesState (chat pattern) ---

def echo_node(state: MessagesState) -> dict:
    last_msg = state["messages"][-1]
    return {"messages": [{"role": "ai", "content": f"Echo: {last_msg.content}"}]}


def build_echo_graph():
    builder = StateGraph(MessagesState)
    builder.add_node("echo", echo_node)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder.compile()


# --- Example 3: Multiple input/output schemas ---

class InputState(TypedDict):
    query: str


class OutputState(TypedDict):
    result: str


class InternalState(TypedDict):
    query: str
    intermediate: str
    result: str


def process_query(state: InputState) -> dict:
    return {"intermediate": f"processed:{state['query']}"}


def format_result(state: InternalState) -> dict:
    return {"result": state["intermediate"].upper()}


def build_schema_graph():
    builder = StateGraph(InternalState, input_schema=InputState, output_schema=OutputState)
    builder.add_node("process", process_query)
    builder.add_node("format", format_result)
    builder.add_edge(START, "process")
    builder.add_edge("process", "format")
    builder.add_edge("format", END)
    return builder.compile()
