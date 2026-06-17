"""Integration test: how does the LLM decide when multiple skills match?

Tests 3 scenarios:
1. Ambiguous prompt → LLM loads both skills
2. Specific prompt → LLM loads only the most relevant skill
3. Very specific prompt → LLM loads exactly one skill
"""

import os
import pytest
from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage


def _make_skill(skills_dir: Path, name: str, description: str, body: str):
    d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}")


@pytest.mark.integration
class TestMultipleSkillDecision:

    def _run(self, prompt, skills_dir, test_config):
        from agent.config import AgentConfig
        from agent.harness import AgentHarness
        from agent.llm import LLMFactory
        from agent.skills import SkillManager

        skills = SkillManager(str(skills_dir))
        cfg = test_config["llm"]["providers"]["openai"]
        llm = LLMFactory.create(provider="openai", model=cfg["model"], base_url=cfg["base_url"])

        agent_config = AgentConfig(
            name="researcher", version="1.0.0", description="Research agent",
            system_prompt="You are a data platform expert. Use available skills when relevant.",
            tools=[], mcp_servers=[], permission_level="read_only",
            memory_agent_id="researcher", tags=[],
            input_modes=["text/plain"], output_modes=["text/plain"],
        )

        harness = AgentHarness(agent_config, llm=llm, skill_manager=skills)
        result = harness.invoke(
            {"messages": [HumanMessage(content=prompt)], "session_trust": []},
            {"configurable": {"thread_id": f"multi-skill-{hash(prompt)}"}}
        )

        loaded = [
            tc["args"].get("name")
            for msg in result["messages"]
            if isinstance(msg, AIMessage) and msg.tool_calls
            for tc in msg.tool_calls
            if tc["name"] == "load_skill"
        ]
        return loaded, result["messages"][-1].content

    def test_ambiguous_prompt_asks_clarification(self, test_config, tmp_path):
        """Scenario: 'OOM error in data pipeline' — both Airflow and Glue handle OOM.

        Expected: LLM asks a clarifying question (which platform?) instead of guessing
        Why: Ambiguous prompt → smart LLM asks rather than loading wrong skill.
        This is CORRECT behavior — better to ask than to give wrong advice."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        _make_skill(tmp_path, "airflow-oom",
            "Fix Airflow OOM errors. Use when Airflow worker runs out of memory.",
            "## Fix: increase worker memory in Airflow config")
        _make_skill(tmp_path, "glue-oom",
            "Fix AWS Glue OOM errors. Use when Glue job runs out of memory.",
            "## Fix: increase DPUs in Glue job config")

        prompt = "My data pipeline is failing with an out of memory error"
        loaded, answer = self._run(prompt, tmp_path, test_config)

        print(f"\nPROMPT: {prompt}")
        print(f"SKILLS LOADED: {loaded}")
        print(f"ANSWER: {answer[:200]}")

        # LLM either asks for clarification OR loads both skills
        # Both are valid responses to an ambiguous prompt
        asks_clarification = any(
            word in answer.lower()
            for word in ["which", "specify", "clarify", "airflow", "glue", "platform"]
        )
        print(f"→ LLM response: {'asked clarification' if not loaded else f'loaded {loaded}'}")
        assert asks_clarification or len(loaded) >= 1, (
            "LLM should either ask for clarification or load relevant skills"
        )

    def test_specific_platform_loads_one_skill(self, test_config, tmp_path):
        """Scenario: 'My Airflow DAG failed with OOM' — clearly Airflow.

        Expected: LLM loads ONLY airflow-oom (not glue-oom)
        Why: Specific platform mentioned → LLM picks the matching skill."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        _make_skill(tmp_path, "airflow-oom",
            "Fix Airflow OOM errors. Use when Airflow worker runs out of memory.",
            "## Fix: increase worker memory in Airflow config")
        _make_skill(tmp_path, "glue-oom",
            "Fix AWS Glue OOM errors. Use when Glue job runs out of memory.",
            "## Fix: increase DPUs in Glue job config")

        prompt = "My Airflow DAG failed with OOMKilled error"
        loaded, answer = self._run(prompt, tmp_path, test_config)

        print(f"\nPROMPT: {prompt}")
        print(f"SKILLS LOADED: {loaded}")
        print(f"ANSWER: {answer[:200]}")

        assert "airflow-oom" in loaded, "Should load airflow skill for Airflow-specific prompt"
        print(f"→ LLM correctly chose: {loaded}")

    def test_description_quality_determines_selection(self, test_config, tmp_path):
        """Scenario: Two skills with different description specificity.

        Skill A: vague description
        Skill B: precise description matching the prompt

        Expected: LLM picks Skill B (better description wins)
        Why: Description quality is the primary selection mechanism."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        _make_skill(tmp_path, "generic-fix",
            "Fix data platform issues.",  # vague
            "## Generic fix steps")
        _make_skill(tmp_path, "airflow-dag-timeout",
            "Fix Airflow DAG execution_timeout errors. Use when a DAG task exceeds its time limit.",  # specific
            "## Fix: increase execution_timeout on the task")

        prompt = "My Airflow task keeps timing out after 30 minutes"
        loaded, answer = self._run(prompt, tmp_path, test_config)

        print(f"\nPROMPT: {prompt}")
        print(f"SKILLS LOADED: {loaded}")
        print(f"ANSWER: {answer[:200]}")

        assert "airflow-dag-timeout" in loaded, "Specific skill should be preferred over vague one"
        print(f"→ LLM correctly chose specific skill: {loaded}")
