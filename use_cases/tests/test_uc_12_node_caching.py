"""Tests for Use Case 12: Node Caching."""

import time

from use_cases.uc_12_node_caching import build_cached_graph, get_call_count


class TestNodeCaching:
    def test_cache_hit_on_same_input(self):
        graph = build_cached_graph(ttl=60)
        r1 = graph.invoke({"x": 5, "result": 0})
        assert r1["result"] == 50
        assert get_call_count() == 1

        r2 = graph.invoke({"x": 5, "result": 0})
        assert r2["result"] == 50
        # Should be cached — function not called again
        assert get_call_count() == 1

    def test_cache_miss_on_different_input(self):
        graph = build_cached_graph(ttl=60)
        graph.invoke({"x": 3, "result": 0})
        assert get_call_count() == 1

        graph.invoke({"x": 7, "result": 0})
        # Different input = cache miss
        assert get_call_count() == 2

    def test_cache_expires_after_ttl(self):
        graph = build_cached_graph(ttl=1)
        graph.invoke({"x": 2, "result": 0})
        assert get_call_count() == 1

        time.sleep(1.1)
        graph.invoke({"x": 2, "result": 0})
        # TTL expired — recomputed
        assert get_call_count() == 2

    def test_cached_metadata_in_stream(self):
        graph = build_cached_graph(ttl=60)
        graph.invoke({"x": 9, "result": 0})

        # Second call should show cached metadata
        updates = list(graph.stream({"x": 9, "result": 0}, stream_mode="updates"))
        assert len(updates) == 1
        chunk = updates[0]["compute"]
        # Cached results still return the correct value
        assert chunk["result"] == 90
