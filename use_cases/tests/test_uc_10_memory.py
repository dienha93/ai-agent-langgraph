"""Tests for Use Case 10: Memory."""

from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from use_cases.uc_10_memory import (
    build_short_term_memory_graph,
    build_store_writer_graph,
    build_store_reader_graph,
)


class TestShortTermMemory:
    def test_facts_accumulate_in_thread(self):
        graph = build_short_term_memory_graph()
        config = {"configurable": {"thread_id": "mem-1"}}

        graph.invoke(
            {"messages": [HumanMessage(content="My name is Alice")], "facts": []},
            config,
        )
        r2 = graph.invoke(
            {"messages": [HumanMessage(content="My name is Bob")]},
            config,
        )
        assert len(r2["facts"]) == 2
        assert "user_name=Alice" in r2["facts"]
        assert "user_name=Bob" in r2["facts"]

    def test_different_threads_isolated(self):
        graph = build_short_term_memory_graph()
        cfg_a = {"configurable": {"thread_id": "mem-a"}}
        cfg_b = {"configurable": {"thread_id": "mem-b"}}

        graph.invoke(
            {"messages": [HumanMessage(content="My name is X")], "facts": []}, cfg_a
        )
        r_b = graph.invoke(
            {"messages": [HumanMessage(content="hello")], "facts": []}, cfg_b
        )
        assert r_b["facts"] == []


class TestLongTermStore:
    def test_write_and_read_across_graphs(self):
        store = InMemoryStore()

        writer = build_store_writer_graph(store)
        writer.invoke({"query": "dark_mode", "result": ""})

        reader = build_store_reader_graph(store)
        result = reader.invoke({"query": "", "result": ""})
        assert result["result"] == "Found: dark_mode"

    def test_read_missing_key(self):
        store = InMemoryStore()
        reader = build_store_reader_graph(store)
        result = reader.invoke({"query": "", "result": ""})
        assert result["result"] == "Not found"
