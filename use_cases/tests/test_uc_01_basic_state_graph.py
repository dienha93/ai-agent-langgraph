"""Tests for Use Case 1: Basic StateGraph."""

from use_cases.uc_01_basic_state_graph import (
    build_counter_graph,
    build_echo_graph,
    build_schema_graph,
)


class TestCounterGraph:
    def test_increments_then_doubles(self):
        graph = build_counter_graph()
        result = graph.invoke({"count": 1, "steps": []})
        # 1 + 1 = 2, then 2 * 2 = 4
        assert result["count"] == 4

    def test_reducer_appends_steps(self):
        graph = build_counter_graph()
        result = graph.invoke({"count": 0, "steps": []})
        assert result["steps"] == ["increment", "double"]

    def test_starting_from_zero(self):
        graph = build_counter_graph()
        result = graph.invoke({"count": 0, "steps": []})
        # 0 + 1 = 1, then 1 * 2 = 2
        assert result["count"] == 2


class TestEchoGraph:
    def test_echoes_user_message(self):
        graph = build_echo_graph()
        result = graph.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert result["messages"][-1].content == "Echo: hello"

    def test_preserves_message_history(self):
        graph = build_echo_graph()
        result = graph.invoke({"messages": [{"role": "user", "content": "test"}]})
        # Should have 2 messages: user input + ai echo
        assert len(result["messages"]) == 2


class TestSchemaGraph:
    def test_input_output_schemas(self):
        graph = build_schema_graph()
        result = graph.invoke({"query": "hello"})
        # Output only contains 'result' key (OutputState)
        assert result == {"result": "PROCESSED:HELLO"}

    def test_internal_state_not_exposed(self):
        graph = build_schema_graph()
        result = graph.invoke({"query": "test"})
        assert "intermediate" not in result
        assert "query" not in result
