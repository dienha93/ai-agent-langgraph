"""Use Case 12: Node Caching — cache expensive node results.

Demonstrates:
- CachePolicy with TTL on nodes
- InMemoryCache for development
- Cache hit detection via __metadata__
- Cache invalidation after TTL expires
"""

import time

from langgraph.cache.memory import InMemoryCache
from langgraph.graph import StateGraph, START, END
from langgraph.types import CachePolicy
from typing_extensions import TypedDict


class ComputeState(TypedDict):
    x: int
    result: int


call_count = {"n": 0}


def expensive_compute(state: ComputeState) -> dict:
    call_count["n"] += 1
    # Simulate expensive work
    return {"result": state["x"] * 10}


def build_cached_graph(ttl: int = 60):
    call_count["n"] = 0
    builder = StateGraph(ComputeState)
    builder.add_node("compute", expensive_compute, cache_policy=CachePolicy(ttl=ttl))
    builder.add_edge(START, "compute")
    builder.add_edge("compute", END)
    return builder.compile(cache=InMemoryCache())


def get_call_count() -> int:
    return call_count["n"]
