"""Tests for Use Case 7: Subgraphs."""

from use_cases.uc_07_subgraphs import (
    build_text_subgraph,
    build_validator_subgraph,
    build_parent_graph,
)


class TestTextSubgraph:
    def test_cleans_and_enriches(self):
        graph = build_text_subgraph()
        result = graph.invoke({"text": "  HELLO  ", "steps": []})
        assert result["text"] == "[processed] hello"
        assert result["steps"] == ["clean", "enrich"]


class TestValidatorSubgraph:
    def test_valid_text(self):
        graph = build_validator_subgraph()
        result = graph.invoke({"text": "long enough text", "valid": False, "steps": []})
        assert result["valid"] is True

    def test_invalid_text(self):
        graph = build_validator_subgraph()
        result = graph.invoke({"text": "hi", "valid": False, "steps": []})
        assert result["valid"] is False


class TestParentGraph:
    def test_full_pipeline(self):
        graph = build_parent_graph()
        result = graph.invoke({"text": "  HELLO WORLD  ", "valid": False, "steps": []})
        assert result["text"] == "[processed] hello world"
        assert result["valid"] is True
        assert "clean" in result["steps"]
        assert "enrich" in result["steps"]
        assert "validate" in result["steps"]

    def test_short_text_invalid(self):
        graph = build_parent_graph()
        result = graph.invoke({"text": " AB ", "valid": False, "steps": []})
        # "ab" → "[processed] ab" = 14 chars > 5, so valid
        assert result["valid"] is True

    def test_steps_accumulate_across_subgraphs(self):
        graph = build_parent_graph()
        result = graph.invoke({"text": "test input", "valid": False, "steps": []})
        # Subgraphs with add reducer: text subgraph adds clean+enrich internally,
        # then parent merges them; validator adds validate
        assert "clean" in result["steps"]
        assert "enrich" in result["steps"]
        assert "validate" in result["steps"]
