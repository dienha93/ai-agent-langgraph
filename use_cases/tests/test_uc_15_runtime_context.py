"""Tests for Use Case 15: Runtime Context."""

from use_cases.uc_15_runtime_context import build_context_graph


class TestRuntimeContext:
    def test_context_injected(self):
        graph = build_context_graph()
        result = graph.invoke(
            {"input": "hello", "result": ""},
            context={"user_id": "alice", "environment": "prod", "model_provider": "anthropic"},
        )
        assert "alice" in result["result"]
        assert "prod" in result["result"]
        assert "anthropic" in result["result"]

    def test_default_context(self):
        graph = build_context_graph()
        result = graph.invoke({"input": "test", "result": ""}, context={})
        assert "anonymous" in result["result"]
        assert "dev" in result["result"]
        assert "openai" in result["result"]

    def test_partial_context_override(self):
        graph = build_context_graph()
        result = graph.invoke(
            {"input": "x", "result": ""},
            context={"user_id": "bob"},
        )
        assert "bob" in result["result"]
        # Defaults for unspecified fields
        assert "dev" in result["result"]
