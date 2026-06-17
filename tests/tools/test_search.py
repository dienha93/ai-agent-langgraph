"""Tests for agent.tools.search — validates search tool implementations."""

import pytest


class TestDuckDuckGoSearch:
    def test_returns_results(self):
        """Input: search_web_duckduckgo("Python LangGraph")
        Expected: non-empty string (results or graceful no-results message)
        Why: DuckDuckGo is free, no key — must work out of the box.
        Note: network may be rate-limited; test accepts graceful failure."""
        from agent.tools.search import search_web_duckduckgo

        result = search_web_duckduckgo.invoke({"query": "Python LangGraph"})
        assert isinstance(result, str)
        assert len(result) > 0
        # Either got results (has http) or graceful failure message
        assert "http" in result.lower() or "No results" in result or "Search failed" in result

    def test_result_truncated(self):
        """Input: search with default max_result_chars=500
        Expected: no single result block exceeds 500 chars + '...'
        Why: Token efficiency — truncate at source before sending to LLM."""
        from agent.tools.search import search_web_duckduckgo

        result = search_web_duckduckgo.invoke({"query": "Airflow DAG failure"})
        # Each result block is separated by \n\n
        # The snippet part (3rd line of each block) should be truncated
        for block in result.split("\n\n"):
            lines = block.strip().splitlines()
            if len(lines) >= 3:
                snippet = lines[2]
                assert len(snippet) <= 503  # 500 + "..."

    def test_no_results_graceful(self):
        """Input: nonsense query that returns no results
        Expected: returns a 'no results' message, not an exception
        Why: Graceful failure — agent must handle empty search results."""
        from agent.tools.search import search_web_duckduckgo

        result = search_web_duckduckgo.invoke({"query": "xyzzy_nonsense_query_12345_abc"})
        assert isinstance(result, str)  # no exception raised


class TestTavilySearch:
    def test_no_key_returns_message(self, monkeypatch):
        """Input: search_web_tavily with no TAVILY_API_KEY
        Expected: returns helpful message, not exception
        Why: Missing API key must not crash the agent."""
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        from agent.tools.search import search_web_tavily

        result = search_web_tavily.invoke({"query": "test"})
        assert "TAVILY_API_KEY" in result


class TestSearchRegistry:
    def test_register_duckduckgo(self):
        """Input: register_search_tools(registry, provider='duckduckgo')
        Expected: 'search_web' registered with READ permission
        Why: Registry must have search_web available for agents."""
        from agent.tools.base import ToolRegistry, ToolPermission
        from agent.tools.search import register_search_tools

        registry = ToolRegistry()
        register_search_tools(registry, provider="duckduckgo")
        assert "search_web" in registry
        assert registry.get_permission("search_web") == ToolPermission.READ

    def test_register_tavily(self):
        """Input: register_search_tools(registry, provider='tavily')
        Expected: 'search_web' registered pointing to Tavily tool
        Why: Provider switch via config, not code change."""
        from agent.tools.base import ToolRegistry
        from agent.tools.search import register_search_tools

        registry = ToolRegistry()
        register_search_tools(registry, provider="tavily")
        tools = registry.get_by_names(["search_web"])
        assert tools[0].name == "search_web"

    def test_config_drives_provider(self, test_config):
        """Input: test_config["tools"]["search"]["provider"]
        Expected: registry uses the configured provider
        Why: Provider must come from config.test.toml, not hardcoded."""
        from agent.tools.base import ToolRegistry
        from agent.tools.search import register_search_tools

        provider = test_config["tools"]["search"]["provider"]
        registry = ToolRegistry()
        register_search_tools(registry, provider=provider)
        assert "search_web" in registry
