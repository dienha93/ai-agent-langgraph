"""Use Case 10: Memory — short-term via state, long-term via Store.

Demonstrates:
- Short-term memory: conversation state persisted via checkpointer (thread-scoped)
- Long-term memory: LangGraph InMemoryStore for cross-thread data
- Store namespaces for organizing memories
- Accessing store in nodes via runtime
"""

from typing import Annotated

from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.store.memory import InMemoryStore
from typing_extensions import TypedDict


# --- Short-term memory (thread-scoped via checkpointer) ---

class ConversationState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    facts: list[str]  # Accumulated facts from conversation


def extract_and_respond(state: ConversationState) -> dict:
    last = state["messages"][-1].content
    facts = list(state.get("facts", []))
    # Simple fact extraction: if user says "my name is X", store it
    if "my name is" in last.lower():
        name = last.split("is")[-1].strip()
        facts.append(f"user_name={name}")
    reply = f"Got it. I know {len(facts)} fact(s) about you."
    return {"messages": [AIMessage(content=reply)], "facts": facts}


def build_short_term_memory_graph():
    builder = StateGraph(ConversationState)
    builder.add_node("respond", extract_and_respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=InMemorySaver())


# --- Long-term memory (cross-thread via Store) ---

class StoreState(TypedDict):
    query: str
    result: str


def save_to_store(state: StoreState, store) -> dict:
    """Save a preference to the store."""
    store.put(("user", "prefs"), "theme", {"value": state["query"]})
    return {"result": f"Saved: {state['query']}"}


def read_from_store(state: StoreState, store) -> dict:
    """Read a preference from the store."""
    item = store.get(("user", "prefs"), "theme")
    if item:
        return {"result": f"Found: {item.value['value']}"}
    return {"result": "Not found"}


def build_store_writer_graph(store: InMemoryStore):
    builder = StateGraph(StoreState)
    builder.add_node("save", save_to_store)
    builder.add_edge(START, "save")
    builder.add_edge("save", END)
    return builder.compile(store=store)


def build_store_reader_graph(store: InMemoryStore):
    builder = StateGraph(StoreState)
    builder.add_node("read", read_from_store)
    builder.add_edge(START, "read")
    builder.add_edge("read", END)
    return builder.compile(store=store)
