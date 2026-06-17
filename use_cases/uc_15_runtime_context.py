"""Use Case 15: Runtime Context — passing dependencies to nodes.

Demonstrates:
- context_schema for typed runtime context (dataclass)
- Accessing context in nodes via runtime parameter
- Passing context at invoke time
- Using context for dependency injection (e.g., provider selection)
"""

from dataclasses import dataclass

from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime
from typing_extensions import TypedDict


@dataclass
class AppContext:
    user_id: str = "anonymous"
    environment: str = "dev"
    model_provider: str = "openai"


class TaskState(TypedDict):
    input: str
    result: str


def process_with_context(state: TaskState, runtime: Runtime[AppContext]) -> dict:
    ctx = runtime.context
    result = f"[{ctx.environment}] User={ctx.user_id} Provider={ctx.model_provider}: {state['input']}"
    return {"result": result}


def build_context_graph():
    builder = StateGraph(TaskState, context_schema=AppContext)
    builder.add_node("process", process_with_context)
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    return builder.compile()
