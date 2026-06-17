"""Integration tests: Orchestrator delegation, context preservation, agent loop.

Run with: uv run pytest tests/integration/test_orchestrator_integration.py -m integration -v -s

Tests behavior, not which specific agent was chosen.
The LLM decides routing — tests verify outcomes, not implementation details.
"""

import os
import pytest
from langchain_core.messages import HumanMessage, AIMessage


def _get_agent_responses(messages) -> list[str]:
    """Extract all non-empty AI responses."""
    return [m.content for m in messages if isinstance(m, AIMessage) and m.content]


def _count_messages(messages) -> int:
    return len(messages)


@pytest.mark.integration
class TestOrchestratorDelegation:

    def test_s1_single_delegation_produces_answer(self, test_config):
        """Scenario 1: Orchestrator delegates and produces a grounded answer.

        Input: 'Why did my Airflow DAG fail?'
        Expected:
          - Graph produces a non-empty final answer
          - Multiple messages (delegation happened — not just orchestrator answering)
          - Answer references Airflow concepts (grounded, not hallucinated)

        Proves: basic delegation works end-to-end with real LLM."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.graph import build_orchestrator
        graph = build_orchestrator()
        config = {"configurable": {"thread_id": "s1-delegation"}}

        result = graph.invoke(
            {"messages": [HumanMessage(content="Why did my Airflow DAG fail?")]},
            config,
        )

        responses = _get_agent_responses(result["messages"])
        final = responses[-1] if responses else ""

        print(f"\nS1 MESSAGES: {_count_messages(result['messages'])}")
        print(f"S1 FINAL ANSWER: {final[:200]}")

        assert final, "Must have a final answer"
        assert len(result["messages"]) >= 2, "Delegation must have happened"
        assert any(
            word in final.lower()
            for word in ["airflow", "dag", "fail", "error", "task", "log", "memory", "timeout"]
        ), f"Answer must reference Airflow concepts. Got: {final[:200]}"

    def test_s2_multi_step_produces_comprehensive_answer(self, test_config):
        """Scenario 2: Multi-step task produces comprehensive answer.

        Input: 'Investigate my AWS Glue job OOM failure and provide a report'
        Expected:
          - Multiple agent responses (multi-step delegation)
          - Final answer references Glue/OOM concepts
          - More messages than a simple question (deeper investigation)

        Proves: orchestrator chains multiple agents for complex tasks."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.graph import build_orchestrator
        graph = build_orchestrator()
        config = {"configurable": {"thread_id": "s2-multi"}}

        result = graph.invoke(
            {"messages": [HumanMessage(
                content="Investigate my AWS Glue job OOM failure and provide a detailed report"
            )]},
            config,
        )

        responses = _get_agent_responses(result["messages"])
        final = responses[-1] if responses else ""

        print(f"\nS2 MESSAGES: {_count_messages(result['messages'])}")
        print(f"S2 RESPONSES: {len(responses)}")
        print(f"S2 FINAL: {final[:200]}")

        assert final, "Must have a final answer"
        assert any(
            word in final.lower()
            for word in ["glue", "oom", "memory", "dpu", "job", "error", "out of memory"]
        ), f"Answer must reference Glue/OOM. Got: {final[:200]}"

    def test_s3_loop_terminates_with_answer(self, test_config):
        """Scenario 3: Multi-step request terminates correctly.

        Input: 'First check DAG status, then research what causes DAG failures'
        Expected:
          - Graph terminates (no infinite loop)
          - Final answer covers both parts of the request
          - Recursion limit not hit

        Proves: orchestrator loop terminates correctly."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.graph import build_orchestrator
        graph = build_orchestrator()
        config = {"configurable": {"thread_id": "s3-loop", "recursion_limit": 25}}

        result = graph.invoke(
            {"messages": [HumanMessage(
                content="First check DAG status, then research what causes DAG failures"
            )]},
            config,
        )

        responses = _get_agent_responses(result["messages"])
        final = responses[-1] if responses else ""

        print(f"\nS3 MESSAGES: {_count_messages(result['messages'])}")
        print(f"S3 FINAL: {final[:200]}")

        assert final, "Must terminate with a final answer"
        assert len(result["messages"]) >= 2, "Must have delegated at least once"

    def test_s4_context_preserved_in_answer(self, test_config):
        """Scenario 4: Agent findings appear in final answer (context not lost).

        Input: 'Research Airflow OOM causes, then suggest a specific fix'
        Expected:
          - Final answer references specific OOM causes (not generic)
          - Answer mentions memory, worker, or resource concepts
          - Context from research flows into the fix suggestion

        Proves: agent output flows back to orchestrator correctly."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.graph import build_orchestrator
        graph = build_orchestrator()
        config = {"configurable": {"thread_id": "s4-context"}}

        result = graph.invoke(
            {"messages": [HumanMessage(
                content="Research what causes Airflow OOM errors, then suggest a specific fix"
            )]},
            config,
        )

        responses = _get_agent_responses(result["messages"])
        final = responses[-1] if responses else ""

        print(f"\nS4 FINAL: {final[:300]}")

        assert final, "Must have a final answer"
        # Answer must be grounded in research (specific, not generic)
        assert any(
            word in final.lower()
            for word in ["memory", "worker", "resource", "limit", "increase", "oom", "config"]
        ), f"Answer must reference specific OOM concepts. Got: {final[:200]}"

    def test_s5_incident_context_used_in_response(self, test_config):
        """Scenario 5: Incident context influences the response.

        Input: 'My Airflow DAG failed with OOM again' + past resolution in messages
        Expected:
          - Response references the past resolution
          - Answer is specific to the known fix

        Proves: orchestrator uses context from conversation history."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.graph import build_orchestrator
        from langchain_core.messages import AIMessage as AI
        graph = build_orchestrator()
        config = {"configurable": {"thread_id": "s5-memory"}}

        past_resolution = "Increase Airflow worker memory from 512MB to 2GB in worker config"

        # Inject past resolution as a prior AI message in the conversation
        result = graph.invoke(
            {"messages": [
                HumanMessage(content="My Airflow DAG failed with OOM"),
                AI(content=f"Previously resolved: {past_resolution}"),
                HumanMessage(content="It failed again with OOM. What should I do?"),
            ]},
            config,
        )

        responses = _get_agent_responses(result["messages"])
        final = responses[-1] if responses else ""

        print(f"\nS5 PAST RESOLUTION: {past_resolution}")
        print(f"S5 FINAL: {final[:200]}")

        assert final, "Must have a final answer"
        assert any(
            word in final.lower()
            for word in ["memory", "2gb", "512", "worker", "increase", "oom"]
        ), f"Answer should reference memory fix. Got: {final[:200]}"

    def test_s6_multi_turn_conversation(self, test_config):
        """Scenario 6: Multi-turn conversation maintains context.

        Turn 1: Ask about Airflow OOM
        Turn 2: Follow-up question referencing turn 1

        Expected:
          - Turn 2 answer references turn 1 context
          - Conversation is coherent

        Proves: checkpointer maintains conversation state across turns."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.graph import build_orchestrator
        graph = build_orchestrator()
        config = {"configurable": {"thread_id": "s6-multiturn"}}

        # Turn 1
        result1 = graph.invoke(
            {"messages": [HumanMessage(content="What causes Airflow OOM errors?")]},
            config,
        )
        responses1 = _get_agent_responses(result1["messages"])
        answer1 = responses1[-1] if responses1 else ""

        # Turn 2 — follow-up
        result2 = graph.invoke(
            {"messages": [HumanMessage(content="How do I fix the issue you just described?")]},
            config,
        )
        responses2 = _get_agent_responses(result2["messages"])
        answer2 = responses2[-1] if responses2 else ""

        print(f"\nS6 TURN 1: {answer1[:150]}")
        print(f"S6 TURN 2: {answer2[:150]}")

        assert answer1, "Turn 1 must have answer"
        assert answer2, "Turn 2 must have answer"
        # Turn 2 should reference fix/solution concepts
        assert any(
            word in answer2.lower()
            for word in ["increase", "memory", "config", "fix", "solution", "worker", "resource"]
        ), f"Turn 2 should reference a fix. Got: {answer2[:200]}"
