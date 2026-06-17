"""Web search tools using interface pattern.

Each provider implements SearchProvider ABC. The registry selects
the correct implementation based on config.toml [components.search].provider.
"""

from __future__ import annotations

import os

from langchain_core.tools import tool

from agent.core.interfaces import SearchProvider
from agent.tools.base import ToolRegistry, ToolPermission

_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", "3"))
_MAX_CHARS = int(os.getenv("SEARCH_MAX_RESULT_CHARS", "500"))


def _truncate(text: str, max_chars: int = _MAX_CHARS) -> str:
    return text[:max_chars] + "..." if len(text) > max_chars else text


class DuckDuckGoSearch(SearchProvider):
    """DuckDuckGo search (free, no API key)."""

    def search(self, query: str, max_results: int = _MAX_RESULTS) -> str:
        try:
            from ddgs import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            if not results:
                return f"No results found for: {query}"
            lines = []
            for r in results:
                snippet = _truncate(r.get("body", ""))
                lines.append(f"[{r.get('title', '')}]\n{r.get('href', '')}\n{snippet}")
            return "\n\n".join(lines)
        except Exception as e:
            return f"Search failed: {e}"

    def as_tool(self):
        provider = self

        @tool
        def search_web(query: str) -> str:
            """Search the web using DuckDuckGo (free, no API key required).
            Returns top results with title, URL, and snippet."""
            return provider.search(query)

        return search_web


class TavilySearch(SearchProvider):
    """Tavily search (optimized for AI agents, free tier 1000/month)."""

    def search(self, query: str, max_results: int = _MAX_RESULTS) -> str:
        from tavily import TavilyClient

        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return "TAVILY_API_KEY not set — use duckduckgo provider instead"
        try:
            client = TavilyClient(api_key=api_key)
            response = client.search(query, max_results=max_results, include_answer=True)
            parts = []
            if response.get("answer"):
                parts.append(f"Answer: {_truncate(response['answer'])}")
            for r in response.get("results", []):
                snippet = _truncate(r.get("content", ""))
                parts.append(f"[{r.get('title', '')}]\n{r.get('url', '')}\n{snippet}")
            return "\n\n".join(parts) if parts else f"No results for: {query}"
        except Exception as e:
            return f"Search failed: {e}"

    def as_tool(self):
        provider = self

        @tool
        def search_web(query: str) -> str:
            """Search the web using Tavily (optimized for AI agents).
            Returns synthesized answer + top sources."""
            return provider.search(query)

        return search_web


class GoogleSearch(SearchProvider):
    """Google Custom Search API."""

    def search(self, query: str, max_results: int = _MAX_RESULTS) -> str:
        api_key = os.getenv("GOOGLE_API_KEY")
        cx = os.getenv("GOOGLE_CSE_ID")
        if not api_key or not cx:
            return "GOOGLE_API_KEY and GOOGLE_CSE_ID not set"
        try:
            import requests
            resp = requests.get(
                "https://www.googleapis.com/customsearch/v1",
                params={"key": api_key, "cx": cx, "q": query, "num": max_results},
            )
            data = resp.json()
            items = data.get("items", [])
            if not items:
                return f"No results for: {query}"
            lines = []
            for item in items:
                snippet = _truncate(item.get("snippet", ""))
                lines.append(f"[{item.get('title', '')}]\n{item.get('link', '')}\n{snippet}")
            return "\n\n".join(lines)
        except Exception as e:
            return f"Search failed: {e}"

    def as_tool(self):
        provider = self

        @tool
        def search_web(query: str) -> str:
            """Search the web using Google Custom Search API.
            Returns top results with title, URL, and snippet."""
            return provider.search(query)

        return search_web


# Registry
SEARCH_PROVIDERS: dict[str, type[SearchProvider]] = {
    "duckduckgo": DuckDuckGoSearch,
    "tavily": TavilySearch,
    "google": GoogleSearch,
}


def register_search_tools(registry: ToolRegistry, provider: str = "duckduckgo") -> None:
    """Register the configured search tool in the registry."""
    cls = SEARCH_PROVIDERS.get(provider, DuckDuckGoSearch)
    registry.register("search_web", ToolPermission.READ, cls().as_tool())


# Backward-compatible exports (used by tests)
search_web_duckduckgo = DuckDuckGoSearch().as_tool()
search_web_tavily = TavilySearch().as_tool()
