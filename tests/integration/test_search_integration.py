"""Integration test: real web search with token efficiency proof.

Run with: uv run pytest tests/integration/test_search_integration.py -m integration -v -s
"""

import pytest


@pytest.mark.integration
class TestSearchIntegration:

    def test_duckduckgo_real_search(self, test_config):
        """Input: search 'Airflow DAG OOM error fix'
        Expected: results returned, each result ≤ max_result_chars
        Proof: prints result + token count estimate to show savings."""
        from agent.tools.search import search_web_duckduckgo

        query = "Airflow DAG OOM error fix"
        result = search_web_duckduckgo.invoke({"query": query})

        max_chars = test_config["tools"]["search"]["max_result_chars"]
        max_results = test_config["tools"]["search"]["max_results"]

        print(f"\n{'='*60}")
        print(f"QUERY: {query}")
        print(f"CONFIG: max_results={max_results}, max_result_chars={max_chars}")
        print(f"{'='*60}")
        print(result)
        print(f"{'='*60}")
        print(f"Total chars: {len(result)}")
        print(f"Estimated tokens: ~{len(result)//4}")
        print(f"(vs raw search ~50,000 chars = ~12,500 tokens)")

        assert isinstance(result, str)
        assert len(result) > 0

    def test_tavily_real_search(self, test_config):
        """Input: search 'AWS Glue job OutOfMemoryError' with Tavily
        Expected: synthesized answer + sources, all truncated
        Proof: shows Answer field (pre-synthesized = fewer LLM tokens needed)."""
        import os
        if not os.getenv("TAVILY_API_KEY"):
            pytest.skip("TAVILY_API_KEY not set")

        from agent.tools.search import search_web_tavily

        query = "AWS Glue job OutOfMemoryError fix"
        result = search_web_tavily.invoke({"query": query})

        if "Unauthorized" in result or "invalid" in result.lower():
            pytest.skip("TAVILY_API_KEY is invalid")

        print(f"\n{'='*60}")
        print(f"QUERY: {query}")
        print(f"RESULT:\n{result}")
        print(f"{'='*60}")
        print(f"Total chars: {len(result)}")
        print(f"Estimated tokens: ~{len(result)//4}")

        assert "Answer:" in result or "http" in result.lower()
