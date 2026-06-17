"""Tests for Use Case 6: Human-in-the-Loop."""

from langgraph.types import Command

from use_cases.uc_06_human_in_the_loop import build_approval_graph, build_multi_interrupt_graph


class TestApprovalGraph:
    def test_interrupt_pauses_execution(self):
        graph = build_approval_graph()
        config = {"configurable": {"thread_id": "t1"}}

        # First invoke hits interrupt — graph pauses
        result = graph.invoke(
            {"action": "restart server", "approved": False, "result": ""},
            config,
        )
        # After interrupt, state should have the proposed action but no result yet
        state = graph.get_state(config)
        assert state.next == ("ask",)  # Paused at ask node

    def test_resume_with_approval(self):
        graph = build_approval_graph()
        config = {"configurable": {"thread_id": "t2"}}

        graph.invoke({"action": "deploy", "approved": False, "result": ""}, config)
        # Resume with "yes"
        result = graph.invoke(Command(resume="yes"), config)
        assert result["approved"] is True
        assert "Done: Execute: deploy" in result["result"]

    def test_resume_with_rejection(self):
        graph = build_approval_graph()
        config = {"configurable": {"thread_id": "t3"}}

        graph.invoke({"action": "delete db", "approved": False, "result": ""}, config)
        result = graph.invoke(Command(resume="no"), config)
        assert result["approved"] is False
        assert "Cancelled" in result["result"]


class TestMultiInterrupt:
    def test_multiple_interrupts_sequential(self):
        graph = build_multi_interrupt_graph()
        config = {"configurable": {"thread_id": "m1"}}

        # First invoke — hits first interrupt
        graph.invoke({"steps": ["step1", "step2"], "approvals": [], "final": ""}, config)

        # Resume first interrupt
        graph.invoke(Command(resume="yes"), config)

        # Resume second interrupt
        result = graph.invoke(Command(resume="no"), config)
        assert result["approvals"] == ["step1:yes", "step2:no"]
        assert result["final"] == "all steps reviewed"
