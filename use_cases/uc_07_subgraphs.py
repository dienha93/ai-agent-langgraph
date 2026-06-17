"""Use Case 7: Subgraphs — nested graphs as nodes.

Demonstrates:
- Compiling a graph and using it as a node in a parent graph
- Subgraph with its own internal state
- Parent graph orchestrating multiple subgraphs
- State mapping between parent and child graphs
"""

from typing import Annotated
from operator import add

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


# --- Subgraph 1: Text processor ---

class TextState(TypedDict):
    text: str
    steps: Annotated[list[str], add]


def clean_text(state: TextState) -> dict:
    return {"text": state["text"].strip().lower(), "steps": ["clean"]}


def enrich_text(state: TextState) -> dict:
    return {"text": f"[processed] {state['text']}", "steps": ["enrich"]}


def build_text_subgraph():
    builder = StateGraph(TextState)
    builder.add_node("clean", clean_text)
    builder.add_node("enrich", enrich_text)
    builder.add_edge(START, "clean")
    builder.add_edge("clean", "enrich")
    builder.add_edge("enrich", END)
    return builder.compile()


# --- Subgraph 2: Validator ---

class ValidState(TypedDict):
    text: str
    valid: bool
    steps: Annotated[list[str], add]


def validate(state: ValidState) -> dict:
    is_valid = len(state["text"]) > 5
    return {"valid": is_valid, "steps": ["validate"]}


def build_validator_subgraph():
    builder = StateGraph(ValidState)
    builder.add_node("validate", validate)
    builder.add_edge(START, "validate")
    builder.add_edge("validate", END)
    return builder.compile()


# --- Parent graph using subgraphs as nodes ---

class PipelineState(TypedDict):
    text: str
    valid: bool
    steps: Annotated[list[str], add]


def build_parent_graph():
    text_processor = build_text_subgraph()
    validator = build_validator_subgraph()

    builder = StateGraph(PipelineState)
    builder.add_node("process", text_processor)
    builder.add_node("validate", validator)
    builder.add_edge(START, "process")
    builder.add_edge("process", "validate")
    builder.add_edge("validate", END)
    return builder.compile()
