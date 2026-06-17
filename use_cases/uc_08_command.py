"""Use Case 8: Command — state update + routing in one step.

Demonstrates:
- Returning Command from a node to update state AND route simultaneously
- Dynamic routing via Command(goto=...) replacing conditional edges
- Command with type annotations for graph rendering
"""

from typing import Literal

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command


class OrderState(TypedDict):
    order_type: str
    amount: float
    status: str
    discount: float


def classify_order(state: OrderState) -> Command[Literal["process_vip", "process_standard"]]:
    if state["amount"] > 100:
        return Command(
            update={"order_type": "vip", "discount": 0.2},
            goto="process_vip",
        )
    return Command(
        update={"order_type": "standard", "discount": 0.0},
        goto="process_standard",
    )


def process_vip(state: OrderState) -> dict:
    final = state["amount"] * (1 - state["discount"])
    return {"status": f"VIP order processed: ${final:.2f}"}


def process_standard(state: OrderState) -> dict:
    return {"status": f"Standard order processed: ${state['amount']:.2f}"}


def build_command_graph():
    builder = StateGraph(OrderState)
    builder.add_node("classify", classify_order)
    builder.add_node("process_vip", process_vip)
    builder.add_node("process_standard", process_standard)
    builder.add_edge(START, "classify")
    builder.add_edge("process_vip", END)
    builder.add_edge("process_standard", END)
    return builder.compile()


# --- Example 2: Command in a loop (state update + conditional continue) ---

class CountState(TypedDict):
    value: int
    history: list[str]


def count_step(state: CountState) -> Command[Literal["count_step", "__end__"]]:
    new_val = state["value"] + 1
    history = state.get("history", []) + [f"v={new_val}"]
    if new_val >= 3:
        return Command(update={"value": new_val, "history": history}, goto=END)
    return Command(update={"value": new_val, "history": history}, goto="count_step")


def build_command_loop():
    builder = StateGraph(CountState)
    builder.add_node("count_step", count_step)
    builder.add_edge(START, "count_step")
    return builder.compile()
