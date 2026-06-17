"""Use Case 9: Send API / Map-Reduce — parallel fan-out.

Demonstrates:
- Send() to dynamically create parallel branches
- Fan-out: one node generates items, each processed in parallel
- Fan-in: results collected back via reducer
- Different state per parallel branch
"""

from typing import Annotated
from operator import add

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


# --- Main state ---

class MapReduceState(TypedDict):
    topics: list[str]
    results: Annotated[list[str], add]


# --- Worker state (different from main state) ---

class WorkerState(TypedDict):
    topic: str
    results: Annotated[list[str], add]


def generate_worker(state: WorkerState) -> dict:
    return {"results": [f"Report on: {state['topic'].upper()}"]}


def fan_out_to_workers(state: MapReduceState) -> list[Send]:
    return [Send("worker", {"topic": t, "results": []}) for t in state["topics"]]


def build_map_reduce_graph():
    builder = StateGraph(MapReduceState)
    builder.add_node("worker", generate_worker)
    builder.add_conditional_edges(START, fan_out_to_workers)
    builder.add_edge("worker", END)
    return builder.compile()
