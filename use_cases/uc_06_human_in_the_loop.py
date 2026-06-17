"""Use Case 6: Human-in-the-Loop — interrupt and resume.

Demonstrates:
- interrupt() to pause graph execution and wait for human input
- Command(resume=value) to provide input and continue
- Checkpointer required for interrupt to work
- Multiple interrupts in sequence
"""

from typing_extensions import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt


class ApprovalState(TypedDict):
    action: str
    approved: bool
    result: str


def propose_action(state: ApprovalState) -> dict:
    return {"action": f"Execute: {state['action']}"}


def ask_approval(state: ApprovalState) -> dict:
    answer = interrupt(f"Do you approve: '{state['action']}'? (yes/no)")
    return {"approved": answer.lower() == "yes"}


def execute_action(state: ApprovalState) -> dict:
    if state["approved"]:
        return {"result": f"Done: {state['action']}"}
    return {"result": "Cancelled by user"}


def build_approval_graph():
    builder = StateGraph(ApprovalState)
    builder.add_node("propose", propose_action)
    builder.add_node("ask", ask_approval)
    builder.add_node("execute", execute_action)
    builder.add_edge(START, "propose")
    builder.add_edge("propose", "ask")
    builder.add_edge("ask", "execute")
    builder.add_edge("execute", END)
    return builder.compile(checkpointer=InMemorySaver())


# --- Example 2: Multiple interrupts (multi-step approval) ---

class MultiStepState(TypedDict):
    steps: list[str]
    approvals: list[str]
    final: str


def collect_approvals(state: MultiStepState) -> dict:
    approvals = []
    for step in state["steps"]:
        answer = interrupt(f"Approve step: {step}?")
        approvals.append(f"{step}:{answer}")
    return {"approvals": approvals, "final": "all steps reviewed"}


def build_multi_interrupt_graph():
    builder = StateGraph(MultiStepState)
    builder.add_node("collect", collect_approvals)
    builder.add_edge(START, "collect")
    builder.add_edge("collect", END)
    return builder.compile(checkpointer=InMemorySaver())
