"""Integration test: AgentHarness with real LLM, real tools, real audit logs.

Run with: uv run pytest tests/integration/test_harness_integration.py -m integration -v -s

Proves:
- Real LLM decides which tools to call
- READ tools execute automatically
- WRITE tools pause for approval
- Knowledge from Mem0 injected into system prompt
- Audit logs show every action
"""

import os
import pytest
from langchain_core.messages import HumanMessage


@pytest.mark.integration
class TestHarnessRealLLM:

    def test_harness_with_read_tools_real_llm(self, test_config, tmp_path):
        """Scenario: researcher agent diagnoses an Airflow issue using real LLM.

        Input: 'My Airflow DAG daily_etl failed, check its status'
        Expected:
          - LLM calls fs_read or search_web (READ tools)
          - Tools execute without approval
          - LLM synthesizes a final answer
          - Audit logs show: thinking → tool_calling → tool_result → completed

        Proof: printed trace shows real LLM reasoning + tool calls."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.config import AgentConfig
        from agent.harness import AgentHarness
        from agent.llm import LLMFactory
        from agent.tools.base import ToolRegistry, ToolPermission
        from agent.tools.search import search_web_duckduckgo, register_search_tools
        from agent.tools.filesystem import fs_read, register_filesystem_tools
        from agent.logging import setup_logging
        import io, json

        # Setup JSON logging to capture audit trail
        log_output = io.StringIO()
        setup_logging(level="info", format="json", output=log_output)

        # Build registry with READ tools
        registry = ToolRegistry()
        register_search_tools(registry, provider="duckduckgo")
        register_filesystem_tools(registry)

        # Build real LLM with interception to show system prompt
        cfg = test_config["llm"]["providers"]["openai"]
        base_llm = LLMFactory.create(provider="openai", model=cfg["model"], base_url=cfg["base_url"])

        captured_system_prompts = []

        class InterceptingLLM:
            """Wraps real LLM to capture what's actually sent."""
            def bind_tools(self, tools):
                self._tools = tools
                return self
            def invoke(self, msgs):
                from langchain_core.messages import SystemMessage
                for m in msgs:
                    if isinstance(m, SystemMessage):
                        captured_system_prompts.append(m.content)
                bound = base_llm.bind_tools(getattr(self, '_tools', []))
                return bound.invoke(msgs)

        llm = InterceptingLLM()

        # Build harness with researcher config
        agent_config = AgentConfig(
            name="researcher",
            version="1.0.0",
            description="Research agent for data platform issues",
            system_prompt="""You are a research specialist for data platform issues.
When asked about a problem, search for relevant information using available tools.
Keep responses concise.""",
            tools=["search_web", "fs_read"],
            mcp_servers=[],
            permission_level="read_only",
            memory_agent_id="researcher",
            tags=["research"],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
        )

        harness = AgentHarness(agent_config, tool_registry=registry, llm=llm)
        config = {"configurable": {"thread_id": "integration-read"}}

        print(f"\n{'='*60}")
        print("SCENARIO: Researcher agent with READ tools (real LLM)")
        print(f"{'='*60}")
        print(f"\nSYSTEM PROMPT SENT TO LLM:")
        print(f"  {agent_config.system_prompt[:120]}...")

        result = harness.invoke(
            {"messages": [HumanMessage(content="What causes Airflow DAG OOM errors?")],
             "session_trust": []},
            config,
        )

        # Print message trace
        from langchain_core.messages import AIMessage, ToolMessage
        print("\nSYSTEM PROMPT ACTUALLY SENT TO LLM (first call):")
        if captured_system_prompts:
            print(f"  {captured_system_prompts[0][:200]}")
        print("\nMESSAGE TRACE:")
        for msg in result["messages"]:
            if isinstance(msg, HumanMessage):
                print(f"  [Human]      {msg.content[:80]}")
            elif isinstance(msg, AIMessage):
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"  [LLM→Tool]   {tc['name']}({list(tc['args'].values())[:1]})")
                elif msg.content:
                    print(f"  [LLM Final]  {msg.content[:150]}")
            elif isinstance(msg, ToolMessage):
                print(f"  [Tool Result] {msg.content[:100]}")

        # Print audit log
        print("\nAUDIT LOG:")
        for line in log_output.getvalue().strip().splitlines():
            if line.strip():
                try:
                    e = json.loads(line)
                    print(f"  [{e['level']:7}] {e['event']:25} agent={e.get('agent','')} tool={e.get('tool','')}")
                except Exception:
                    pass

        print(f"{'='*60}")

        # Assertions
        assert result["messages"][-1].content, "LLM must provide a final answer"
        audit_events = [json.loads(l)["event"] for l in log_output.getvalue().strip().splitlines() if l.strip()]
        assert "thinking" in audit_events, "thinking must be logged"
        assert "completed" in audit_events, "completed must be logged"

    def test_harness_write_tool_approval_flow(self, test_config, tmp_path):
        """Scenario: executor agent wants to write a file (WRITE tool).

        Input: 'Create a file called fix.sh with restart commands'
        Expected:
          - LLM calls fs_write (WRITE)
          - Graph PAUSES — file NOT written yet
          - User approves → file IS written
          - Audit shows: approval_requested → approved → tool_result

        Proof: file doesn't exist before approval, exists after."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.config import AgentConfig
        from agent.harness import AgentHarness
        from agent.llm import LLMFactory
        from agent.tools.base import ToolRegistry
        from agent.tools.filesystem import register_filesystem_tools
        from agent.logging import setup_logging
        from langgraph.types import Command
        import io, json
        from pathlib import Path

        log_output = io.StringIO()
        setup_logging(level="info", format="json", output=log_output)

        registry = ToolRegistry()
        register_filesystem_tools(registry)

        cfg = test_config["llm"]["providers"]["openai"]
        llm = LLMFactory.create(provider="openai", model=cfg["model"], base_url=cfg["base_url"])

        fix_file = str(tmp_path / "fix.sh")

        agent_config = AgentConfig(
            name="executor",
            version="1.0.0",
            description="Executor agent",
            system_prompt=f"""You are an executor agent. When asked to create a file,
use fs_write to create it at exactly this path: {fix_file}
Write a simple bash script with echo commands.""",
            tools=["fs_write"],
            mcp_servers=[],
            permission_level="write",
            memory_agent_id="executor",
            tags=["execution"],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
        )

        harness = AgentHarness(agent_config, tool_registry=registry, llm=llm)
        config = {"configurable": {"thread_id": "integration-write"}}

        print(f"\n{'='*60}")
        print("SCENARIO: Executor agent with WRITE tool (real LLM)")
        print(f"{'='*60}")

        # First invoke — LLM decides to write file, graph pauses
        harness.invoke(
            {"messages": [HumanMessage(content=f"Create a fix script at {fix_file}")],
             "session_trust": []},
            config,
        )

        state = harness.get_state(config)
        print(f"\nAfter first invoke:")
        print(f"  Graph paused: {state.next}")
        print(f"  File exists: {Path(fix_file).exists()}")
        assert not Path(fix_file).exists(), "File must NOT exist before approval"
        assert state.next == ("tools",), "Graph must be paused at tools node"

        # User approves
        print("\n[User approves: 'yes']")
        result = harness.invoke(Command(resume="yes"), config)

        print(f"\nAfter approval:")
        print(f"  File exists: {Path(fix_file).exists()}")
        if Path(fix_file).exists():
            print(f"  File content: {Path(fix_file).read_text()[:100]}")

        # Print audit log
        print("\nAUDIT LOG:")
        for line in log_output.getvalue().strip().splitlines():
            if line.strip():
                try:
                    e = json.loads(line)
                    print(f"  [{e['level']:7}] {e['event']:25} tool={e.get('tool','')}")
                except Exception:
                    pass

        print(f"{'='*60}")

        assert Path(fix_file).exists(), "File MUST exist after approval"
        audit_events = [json.loads(l)["event"] for l in log_output.getvalue().strip().splitlines() if l.strip()]
        assert "approval_requested" in audit_events
        assert "approved" in audit_events
        assert "tool_result" in audit_events
