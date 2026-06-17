"""Tests for Use Case 4: Persistence & Checkpointing."""

from langchain_core.messages import HumanMessage

from use_cases.uc_04_persistence import build_persistent_chat


class TestPersistence:
    def test_multi_turn_same_thread(self):
        graph = build_persistent_chat()
        config = {"configurable": {"thread_id": "test-1"}}

        r1 = graph.invoke({"messages": [HumanMessage(content="hello")], "turn_count": 0}, config)
        assert r1["turn_count"] == 1
        assert "Turn 1" in r1["messages"][-1].content

        r2 = graph.invoke({"messages": [HumanMessage(content="world")]}, config)
        assert r2["turn_count"] == 2
        assert "Turn 2" in r2["messages"][-1].content

    def test_different_threads_isolated(self):
        graph = build_persistent_chat()
        cfg_a = {"configurable": {"thread_id": "thread-a"}}
        cfg_b = {"configurable": {"thread_id": "thread-b"}}

        graph.invoke({"messages": [HumanMessage(content="a1")], "turn_count": 0}, cfg_a)
        graph.invoke({"messages": [HumanMessage(content="a2")]}, cfg_a)

        r_b = graph.invoke({"messages": [HumanMessage(content="b1")], "turn_count": 0}, cfg_b)
        # Thread B should be at turn 1, not affected by thread A
        assert r_b["turn_count"] == 1

    def test_message_history_accumulates(self):
        graph = build_persistent_chat()
        config = {"configurable": {"thread_id": "test-history"}}

        graph.invoke({"messages": [HumanMessage(content="msg1")], "turn_count": 0}, config)
        r2 = graph.invoke({"messages": [HumanMessage(content="msg2")]}, config)

        # Should have: msg1, reply1, msg2, reply2
        assert len(r2["messages"]) == 4

    def test_get_state(self):
        graph = build_persistent_chat()
        config = {"configurable": {"thread_id": "test-state"}}

        graph.invoke({"messages": [HumanMessage(content="check")], "turn_count": 0}, config)
        state = graph.get_state(config)
        assert state.values["turn_count"] == 1

    def test_get_state_history(self):
        graph = build_persistent_chat()
        config = {"configurable": {"thread_id": "test-hist"}}

        graph.invoke({"messages": [HumanMessage(content="h1")], "turn_count": 0}, config)
        graph.invoke({"messages": [HumanMessage(content="h2")]}, config)

        history = list(graph.get_state_history(config))
        # History includes checkpoints: at least initial + after each invoke
        assert len(history) >= 2
