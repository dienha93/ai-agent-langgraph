"""Use Case 5: Streaming — node-level and values-level streaming.

Demonstrates:
- stream(stream_mode="updates") for node-level updates
- stream(stream_mode="values") for full state after each step
- stream(stream_mode="custom") with StreamWriter for custom events
"""

from typing import Annotated
from operator import add

from langgraph.config import get_stream_writer
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


class PipelineState(TypedDict):
    data: str
    log: Annotated[list[str], add]


def step_a(state: PipelineState) -> dict:
    writer = get_stream_writer()
    writer({"progress": "step_a started"})
    result = state["data"].upper()
    writer({"progress": "step_a done"})
    return {"data": result, "log": ["step_a"]}


def step_b(state: PipelineState) -> dict:
    writer = get_stream_writer()
    writer({"progress": "step_b started"})
    result = state["data"] + "!"
    return {"data": result, "log": ["step_b"]}


def build_streaming_graph():
    builder = StateGraph(PipelineState)
    builder.add_node("step_a", step_a)
    builder.add_node("step_b", step_b)
    builder.add_edge(START, "step_a")
    builder.add_edge("step_a", "step_b")
    builder.add_edge("step_b", END)
    return builder.compile()
