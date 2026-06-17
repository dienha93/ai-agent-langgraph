"""Use Case 4: Persistence & Checkpointing — multi-turn with thread_id.

Demonstrates:
- Compiling with InMemorySaver checkpointer
- Using thread_id to maintain conversation across invocations
- Inspecting checkpoint state (get_state)
- State history (get_state_history)
"""

from typing import Annotated

from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    turn_count: int


def respond(state: ChatState) -> dict:
    last = state["messages"][-1]
    turn = state.get("turn_count", 0) + 1
    reply = AIMessage(content=f"[Turn {turn}] You said: {last.content}")
    return {"messages": [reply], "turn_count": turn}


def build_persistent_chat():
    builder = StateGraph(ChatState)
    builder.add_node("respond", respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=InMemorySaver())
