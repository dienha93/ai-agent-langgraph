"""Tests for Use Case 3: Tool Calling."""

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from use_cases.uc_03_tool_calling import build_tool_agent


class TestToolCalling:
    def test_single_tool_call(self):
        graph = build_tool_agent([{"name": "get_weather", "args": {"city": "london"}}, None])
        result = graph.invoke({"messages": [HumanMessage(content="Weather in London?")]})
        messages = result["messages"]
        # HumanMessage → AIMessage(tool_call) → ToolMessage → AIMessage(final)
        assert len(messages) == 4
        assert "15°C" in messages[-1].content

    def test_multiple_tool_calls(self):
        graph = build_tool_agent([
            {"name": "get_weather", "args": {"city": "tokyo"}},
            {"name": "calculate", "args": {"expression": "2+2"}},
            None,
        ])
        result = graph.invoke({"messages": [HumanMessage(content="Weather and math")]})
        final = result["messages"][-1]
        assert "28°C" in final.content
        assert "4" in final.content

    def test_no_tool_calls(self):
        graph = build_tool_agent([None])
        result = graph.invoke({"messages": [HumanMessage(content="Hello")]})
        assert result["messages"][-1].content == "Result: No tools used"

    def test_unknown_city(self):
        graph = build_tool_agent([{"name": "get_weather", "args": {"city": "atlantis"}}, None])
        result = graph.invoke({"messages": [HumanMessage(content="Weather?")]})
        assert "Unknown city" in result["messages"][-1].content

    def test_calculate_tool(self):
        graph = build_tool_agent([{"name": "calculate", "args": {"expression": "10*5"}}, None])
        result = graph.invoke({"messages": [HumanMessage(content="Calculate")]})
        assert "50" in result["messages"][-1].content

    def test_tool_messages_in_history(self):
        graph = build_tool_agent([{"name": "get_weather", "args": {"city": "nyc"}}, None])
        result = graph.invoke({"messages": [HumanMessage(content="NYC weather")]})
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert "22°C" in tool_msgs[0].content
