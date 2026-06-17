"""Integration test: verify agent skills are activated and followed by real LLM.

Run with: uv run pytest tests/integration/test_skills_integration.py -m integration -v -s

Proves:
1. LLM sees skill catalog in system prompt
2. LLM calls load_skill() when task matches skill description
3. LLM follows the skill's instructions (not just generic response)
4. Skill content appears in conversation context after activation
"""

import os
import pytest
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage


@pytest.mark.integration
class TestSkillActivation:

    def test_airflow_skill_activated_on_matching_prompt(self, test_config, tmp_path):
        """Scenario: User asks about Airflow DAG failure.

        Input: 'My Airflow DAG daily_etl failed with OOMKilled error'
        Expected:
          - LLM sees airflow-troubleshooting in catalog
          - LLM calls load_skill('airflow-troubleshooting')
          - Skill body appears in conversation (ToolMessage)
          - LLM response references skill content (OOMKilled, worker memory, etc.)

        Proof: load_skill tool call visible in message trace."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.config import AgentConfig
        from agent.harness import AgentHarness
        from agent.llm import LLMFactory
        from agent.skills import SkillManager
        from agent.logging import setup_logging
        import io, json

        log_output = io.StringIO()
        setup_logging(level="info", format="json", output=log_output)

        # Use real skills from project
        skills = SkillManager("skills")
        assert skills.skill_count >= 1, "Need at least one skill"

        cfg = test_config["llm"]["providers"]["openai"]
        llm = LLMFactory.create(provider="openai", model=cfg["model"], base_url=cfg["base_url"])

        agent_config = AgentConfig(
            name="researcher",
            version="1.0.0",
            description="Research agent",
            system_prompt="You are a data platform troubleshooting expert. Use available skills when relevant.",
            tools=[],
            mcp_servers=[],
            permission_level="read_only",
            memory_agent_id="researcher",
            tags=[],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
        )

        harness = AgentHarness(agent_config, llm=llm, skill_manager=skills)
        config = {"configurable": {"thread_id": "skill-test-airflow"}}

        prompt = "My Airflow DAG 'daily_etl' failed with OOMKilled error. What should I do?"

        print(f"\n{'='*60}")
        print(f"SCENARIO: Airflow skill activation")
        print(f"PROMPT: {prompt}")
        print(f"\nSKILL CATALOG IN SYSTEM PROMPT:")
        catalog = skills.get_catalog_prompt()
        for line in catalog.splitlines()[:8]:
            print(f"  {line}")
        print(f"{'='*60}")

        result = harness.invoke(
            {"messages": [HumanMessage(content=prompt)], "session_trust": []},
            config,
        )

        # Print full message trace
        print("\nMESSAGE TRACE:")
        skill_was_loaded = False
        skill_content_in_context = False

        for msg in result["messages"]:
            if isinstance(msg, HumanMessage):
                print(f"  [Human]       {msg.content[:80]}")
            elif isinstance(msg, AIMessage):
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"  [LLM→Tool]    {tc['name']}({tc['args']})")
                        if tc["name"] == "load_skill":
                            skill_was_loaded = True
                            print(f"  ✅ SKILL ACTIVATED: {tc['args'].get('name')}")
                elif msg.content:
                    print(f"  [LLM Final]   {msg.content[:200]}")
            elif isinstance(msg, ToolMessage):
                print(f"  [Tool Result] {msg.content[:150]}")
                if "skill_content" in msg.content or "Investigation steps" in msg.content:
                    skill_content_in_context = True
                    print(f"  ✅ SKILL CONTENT IN CONTEXT")

        final = result["messages"][-1]
        print(f"\n{'='*60}")
        print(f"SKILL ACTIVATED: {skill_was_loaded}")
        print(f"SKILL CONTENT IN CONTEXT: {skill_content_in_context}")
        print(f"FINAL ANSWER MENTIONS OOM: {'OOM' in final.content or 'memory' in final.content.lower()}")

        print(f"\nAUDIT LOG (agent perspective):")
        for line in log_output.getvalue().strip().splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
                extras = " ".join(
                    f"{k}={repr(v)[:50]}"
                    for k, v in e.items()
                    if k not in ("level", "event", "timestamp")
                )
                marker = "⭐" if e["event"] == "skill_activated" else "  "
                print(f"  {marker} [{e['level']:7}] {e['event']:20} {extras}")
            except Exception:
                pass
        print(f"{'='*60}")

        # Assertions
        assert skill_was_loaded, (
            "LLM should have called load_skill() for Airflow OOM issue. "
            "Check that airflow-troubleshooting skill description matches the prompt."
        )
        assert skill_content_in_context, "Skill body must appear in conversation context"
        assert final.content, "LLM must provide a final answer"
        # LLM should reference skill content (OOM → memory fix)
        assert any(
            word in final.content.lower()
            for word in ["memory", "oom", "worker", "resource", "increase"]
        ), f"LLM answer should reference skill content. Got: {final.content[:200]}"

    def test_skill_not_activated_for_unrelated_prompt(self, test_config):
        """Scenario: User asks something unrelated to any skill.

        Input: 'What is 2 + 2?'
        Expected: LLM does NOT call load_skill (no skill matches)
        Proof: no load_skill in message trace."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.config import AgentConfig
        from agent.harness import AgentHarness
        from agent.llm import LLMFactory
        from agent.skills import SkillManager

        skills = SkillManager("skills")
        cfg = test_config["llm"]["providers"]["openai"]
        llm = LLMFactory.create(provider="openai", model=cfg["model"], base_url=cfg["base_url"])

        agent_config = AgentConfig(
            name="researcher",
            version="1.0.0",
            description="Research agent",
            system_prompt="You are a helpful assistant.",
            tools=[],
            mcp_servers=[],
            permission_level="read_only",
            memory_agent_id="researcher",
            tags=[],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
        )

        harness = AgentHarness(agent_config, llm=llm, skill_manager=skills)
        config = {"configurable": {"thread_id": "skill-test-unrelated"}}

        result = harness.invoke(
            {"messages": [HumanMessage(content="What is 2 + 2?")], "session_trust": []},
            config,
        )

        skill_calls = [
            tc["name"]
            for msg in result["messages"]
            if isinstance(msg, AIMessage) and msg.tool_calls
            for tc in msg.tool_calls
            if tc["name"] == "load_skill"
        ]

        print(f"\nSKILL CALLS for 'What is 2+2?': {skill_calls}")
        assert len(skill_calls) == 0, f"No skill should activate for math question, got: {skill_calls}"
        assert "4" in result["messages"][-1].content
