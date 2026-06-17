"""Tests for Use Case 2: Conditional Edges."""

from use_cases.uc_02_conditional_edges import (
    build_ticket_router,
    build_entry_router,
    build_loop_graph,
)


class TestTicketRouter:
    def test_routes_to_auth(self):
        graph = build_ticket_router()
        result = graph.invoke({"issue": "I can't login", "category": "", "response": ""})
        assert result["category"] == "auth"
        assert "password" in result["response"].lower() or "reset" in result["response"].lower()

    def test_routes_to_performance(self):
        graph = build_ticket_router()
        result = graph.invoke({"issue": "App is very slow", "category": "", "response": ""})
        assert result["category"] == "performance"
        assert "metrics" in result["response"].lower()

    def test_routes_to_general(self):
        graph = build_ticket_router()
        result = graph.invoke({"issue": "I have a billing question", "category": "", "response": ""})
        assert result["category"] == "general"
        assert "support" in result["response"].lower()


class TestEntryRouter:
    def test_get_request(self):
        graph = build_entry_router()
        result = graph.invoke({"method": "GET", "body": "", "result": ""})
        assert result["result"] == "GET response"

    def test_post_request(self):
        graph = build_entry_router()
        result = graph.invoke({"method": "POST", "body": "data", "result": ""})
        assert result["result"] == "POST received: data"


class TestLoopGraph:
    def test_loops_until_condition(self):
        graph = build_loop_graph()
        result = graph.invoke({"value": 0, "iterations": 0})
        assert result["value"] == 5
        assert result["iterations"] == 5

    def test_exits_immediately_if_met(self):
        graph = build_loop_graph()
        result = graph.invoke({"value": 10, "iterations": 0})
        # Already >= 5, but step runs once from START before condition check
        assert result["value"] == 11
        assert result["iterations"] == 1

    def test_partial_loop(self):
        graph = build_loop_graph()
        result = graph.invoke({"value": 3, "iterations": 0})
        assert result["value"] == 5
        assert result["iterations"] == 2
