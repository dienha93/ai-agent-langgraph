"""Tests for Use Case 13: Functional API."""

from use_cases.uc_13_functional_api import etl_pipeline, simple_workflow


class TestFunctionalAPI:
    def test_etl_pipeline(self):
        config = {"configurable": {"thread_id": "etl-1"}}
        result = etl_pipeline.invoke(["http://a.com", "http://b.com"], config)
        assert len(result) == 2
        assert result[0]["valid"] is True
        assert "DATA_FROM:HTTP://A.COM" in result[0]["data"]

    def test_simple_workflow(self):
        config = {"configurable": {"thread_id": "simple-1"}}
        result = simple_workflow.invoke(5, config)
        assert result == 11  # 5*2+1

    def test_empty_input(self):
        config = {"configurable": {"thread_id": "etl-empty"}}
        result = etl_pipeline.invoke([], config)
        assert result == []

    def test_persistence_across_calls(self):
        config = {"configurable": {"thread_id": "simple-persist"}}
        r1 = simple_workflow.invoke(3, config)
        assert r1 == 7
        # Can get state from checkpointer
        state = simple_workflow.get_state(config)
        assert state is not None
