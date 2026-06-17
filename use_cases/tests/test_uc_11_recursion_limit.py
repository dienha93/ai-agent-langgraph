"""Tests for Use Case 11: Recursion Limit & RemainingSteps."""

import pytest
from langgraph.errors import GraphRecursionError

from use_cases.uc_11_recursion_limit import build_infinite_graph, build_smart_graph


class TestRecursionLimit:
    def test_raises_on_limit(self):
        graph = build_infinite_graph()
        with pytest.raises(GraphRecursionError):
            graph.invoke({"count": 0}, {"recursion_limit": 5})

    def test_count_before_error(self):
        graph = build_infinite_graph()
        try:
            graph.invoke({"count": 0}, {"recursion_limit": 10})
        except GraphRecursionError:
            pass  # Expected


class TestRemainingSteps:
    def test_graceful_exit_before_limit(self):
        graph = build_smart_graph()
        result = graph.invoke({"value": 0, "status": "running"}, {"recursion_limit": 8})
        assert result["status"] == "graceful_exit"
        # Should have incremented some times but stopped gracefully
        assert result["value"] > 0

    def test_low_limit_exits_quickly(self):
        graph = build_smart_graph()
        result = graph.invoke({"value": 0, "status": "running"}, {"recursion_limit": 4})
        assert result["status"] == "graceful_exit"
        # With limit=4, remaining starts low, exits fast
        assert result["value"] <= 3
