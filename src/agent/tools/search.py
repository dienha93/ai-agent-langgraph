"""Backward compat shim — use agent.providers.search instead."""
from agent.providers.search import *  # noqa: F401,F403
from agent.providers.search import (  # noqa: F401
    register_search_tools, SEARCH_PROVIDERS,
    DuckDuckGoSearch, TavilySearch, GoogleSearch,
    search_web_duckduckgo, search_web_tavily,
)
