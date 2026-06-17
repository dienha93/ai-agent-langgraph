"""Tests for Use Case 5: Streaming."""

from use_cases.uc_05_streaming import build_streaming_graph


class TestStreaming:
    def test_stream_updates_mode(self):
        graph = build_streaming_graph()
        chunks = list(graph.stream({"data": "hello", "log": []}, stream_mode="updates"))
        # Should get one chunk per node
        assert len(chunks) == 2
        # First chunk from step_a
        assert chunks[0]["step_a"]["data"] == "HELLO"
        # Second chunk from step_b
        assert chunks[1]["step_b"]["data"] == "HELLO!"

    def test_stream_values_mode(self):
        graph = build_streaming_graph()
        chunks = list(graph.stream({"data": "hi", "log": []}, stream_mode="values"))
        # values mode: initial state + state after each node
        assert len(chunks) == 3
        assert chunks[0]["data"] == "hi"       # initial
        assert chunks[1]["data"] == "HI"       # after step_a
        assert chunks[2]["data"] == "HI!"      # after step_b

    def test_stream_custom_events(self):
        graph = build_streaming_graph()
        custom_events = []
        for mode, chunk in graph.stream({"data": "x", "log": []}, stream_mode=["custom", "updates"]):
            if mode == "custom":
                custom_events.append(chunk)
        # step_a emits 2 custom events, step_b emits 1
        assert len(custom_events) == 3
        assert custom_events[0] == {"progress": "step_a started"}

    def test_final_state_correct(self):
        graph = build_streaming_graph()
        result = graph.invoke({"data": "test", "log": []})
        assert result["data"] == "TEST!"
        assert result["log"] == ["step_a", "step_b"]
