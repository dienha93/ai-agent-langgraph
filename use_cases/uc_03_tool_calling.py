"""Use Case 3: Tool Calling — ReAct loop with tools.

Demonstrates:
- Defining tools with @tool decorator
- Tool node (ToolNode) for automatic tool execution
- Conditional edge: if tool_calls → execute tools → loop back to LLM
- Simulating tool-calling LLM without real API (using FakeToolCallingModel)
"""

from typing import Annotated, Literal
from operator import add

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, AnyMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict


# --- Tools ---

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    weather_data = {"london": "15°C, cloudy", "tokyo": "28°C, sunny", "nyc": "22°C, rainy"}
    return weather_data.get(city.lower(), f"Unknown city: {city}")


@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression."""
    try:
        return str(eval(expression))  # noqa: S307
    except Exception as e:
        return f"Error: {e}"


TOOLS = [get_weather, calculate]


# --- State ---

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# --- Graph with simulated tool-calling (no real LLM) ---

def build_tool_agent(tool_call_sequence: list[dict | None]):
    """Build a tool-calling agent with a predetermined sequence of responses.

    tool_call_sequence: list where each item is either:
      - dict with {name, args} to simulate a tool call
      - None to simulate a final text response
    """
    call_index = {"i": 0}

    def agent_node(state: AgentState) -> dict:
        idx = call_index["i"]
        call_index["i"] += 1

        if idx < len(tool_call_sequence) and tool_call_sequence[idx] is not None:
            tc = tool_call_sequence[idx]
            msg = AIMessage(
                content="",
                tool_calls=[{"id": f"call_{idx}", "name": tc["name"], "args": tc["args"]}],
            )
        else:
            # Final response — summarize tool results
            tool_results = [
                m.content for m in state["messages"] if isinstance(m, ToolMessage)
            ]
            summary = "; ".join(tool_results) if tool_results else "No tools used"
            msg = AIMessage(content=f"Result: {summary}")
        return {"messages": [msg]}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue)
    builder.add_edge("tools", "agent")
    return builder.compile()
