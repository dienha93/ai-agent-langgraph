"""Tests for Use Case 9: Send API / Map-Reduce."""

from use_cases.uc_09_send_map_reduce import build_map_reduce_graph


class TestMapReduce:
    def test_parallel_processing(self):
        graph = build_map_reduce_graph()
        result = graph.invoke({"topics": ["python", "rust", "go"], "results": []})
        assert len(result["results"]) == 3
        assert "Report on: PYTHON" in result["results"]
        assert "Report on: RUST" in result["results"]
        assert "Report on: GO" in result["results"]

    def test_single_item(self):
        graph = build_map_reduce_graph()
        result = graph.invoke({"topics": ["ai"], "results": []})
        assert result["results"] == ["Report on: AI"]

    def test_empty_topics(self):
        graph = build_map_reduce_graph()
        result = graph.invoke({"topics": [], "results": []})
        assert result["results"] == []

    def test_results_reducer_appends(self):
        graph = build_map_reduce_graph()
        result = graph.invoke({"topics": ["a", "b"], "results": ["existing"]})
        # Existing + 2 new results
        assert "existing" in result["results"]
        assert len(result["results"]) == 3
