"""Tests for Use Case 8: Command."""

from use_cases.uc_08_command import build_command_graph, build_command_loop


class TestCommandGraph:
    def test_vip_order(self):
        graph = build_command_graph()
        result = graph.invoke({"order_type": "", "amount": 150.0, "status": "", "discount": 0.0})
        assert result["order_type"] == "vip"
        assert result["discount"] == 0.2
        assert "VIP" in result["status"]
        assert "120.00" in result["status"]  # 150 * 0.8

    def test_standard_order(self):
        graph = build_command_graph()
        result = graph.invoke({"order_type": "", "amount": 50.0, "status": "", "discount": 0.0})
        assert result["order_type"] == "standard"
        assert result["discount"] == 0.0
        assert "Standard" in result["status"]

    def test_boundary_amount(self):
        graph = build_command_graph()
        result = graph.invoke({"order_type": "", "amount": 100.0, "status": "", "discount": 0.0})
        # 100 is not > 100, so standard
        assert result["order_type"] == "standard"


class TestCommandLoop:
    def test_loops_to_target(self):
        graph = build_command_loop()
        result = graph.invoke({"value": 0, "history": []})
        assert result["value"] == 3
        assert result["history"] == ["v=1", "v=2", "v=3"]

    def test_already_at_target(self):
        graph = build_command_loop()
        result = graph.invoke({"value": 2, "history": []})
        # One more step: 2+1=3 >= 3, exits
        assert result["value"] == 3
        assert result["history"] == ["v=3"]
