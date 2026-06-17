"""Tests for Use Case 14: Multi-Agent Handoffs."""

from langchain_core.messages import HumanMessage

from use_cases.uc_14_multi_agent_handoffs import build_multi_agent_graph


class TestMultiAgentHandoffs:
    def test_routes_to_researcher(self):
        graph = build_multi_agent_graph()
        result = graph.invoke({
            "messages": [HumanMessage(content="help")],
            "task": "Research best practices for Airflow",
        })
        assert "Research findings" in result["result"]
        assert result["active_agent"] == "supervisor"

    def test_routes_to_writer(self):
        graph = build_multi_agent_graph()
        result = graph.invoke({
            "messages": [HumanMessage(content="help")],
            "task": "Write a report on performance",
        })
        assert "Written content" in result["result"]

    def test_supervisor_ends_after_result(self):
        graph = build_multi_agent_graph()
        result = graph.invoke({
            "messages": [HumanMessage(content="go")],
            "task": "Find the root cause",
        })
        # Final message from supervisor
        last_msg = result["messages"][-1]
        assert "Final:" in last_msg.content

    def test_find_keyword_routes_to_researcher(self):
        graph = build_multi_agent_graph()
        result = graph.invoke({
            "messages": [HumanMessage(content="start")],
            "task": "Find why the DAG failed",
        })
        assert "Research findings" in result["result"]
