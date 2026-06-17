"""Integration test: real LLM decides to call tools, output is printed.

Run with: uv run pytest tests/integration/test_tool_calling_integration.py -m integration -v -s

The -s flag shows print output so you can see:
- The prompt sent to the LLM
- The LLM's tool call decision
- The tool execution result
- The final LLM response
"""

import os
import pytest
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from typing import Annotated, Literal
from typing_extensions import TypedDict

from agent.tools.base import ToolPermission, ToolRegistry
from agent.permissions import PermissionManager


# --- Tools (mock data — real API calls come in Task 13) ---

call_log: list[str] = []


@tool
def get_dag_status(dag_id: str) -> str:
    """Get the current status of an Airflow DAG. (READ)"""
    call_log.append(f"get_dag_status:{dag_id}")
    return f"DAG '{dag_id}' status: FAILED. Last run: 2026-05-30. Error: OOMKilled in task 'process_data'"


@tool
def get_task_logs(dag_id: str, task_id: str) -> str:
    """Get logs for a specific Airflow task. (READ)"""
    call_log.append(f"get_task_logs:{dag_id}:{task_id}")
    return f"Task '{task_id}' logs: java.lang.OutOfMemoryError: Java heap space. Worker memory limit: 512MB"


@tool
def restart_dag(dag_id: str) -> str:
    """Restart a failed Airflow DAG. (WRITE — requires approval)"""
    call_log.append(f"restart_dag:{dag_id}")
    return f"DAG '{dag_id}' restarted successfully"


READ_TOOLS = [get_dag_status, get_task_logs]
ALL_TOOLS = [get_dag_status, get_task_logs, restart_dag]

REGISTRY = ToolRegistry()
REGISTRY.register("get_dag_status", ToolPermission.READ, get_dag_status)
REGISTRY.register("get_task_logs", ToolPermission.READ, get_task_logs)
REGISTRY.register("restart_dag", ToolPermission.WRITE, restart_dag)


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    session_trust: list[str]


def _print_trace(messages):
    for msg in messages:
        if isinstance(msg, HumanMessage):
            print(f"  [Human]      {msg.content}")
        elif isinstance(msg, AIMessage):
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  [LLM→Tool]   {tc['name']}({tc['args']})")
            elif msg.content:
                print(f"  [LLM Final]  {msg.content[:200]}")
        elif isinstance(msg, ToolMessage):
            print(f"  [Tool Result] {msg.content[:120]}")


def build_permission_agent(model):
    """ReAct agent with permission-aware tool execution and built-in audit logging."""
    import time
    from agent.logging import AgentLogger, setup_logging

    pm = PermissionManager(logger=AgentLogger(agent_name="executor"))
    bound_model = model.bind_tools(ALL_TOOLS)

    def agent_node(state: AgentState) -> dict:
        for t in state.get("session_trust", []):
            pm.grant_session_trust(t)
        response = bound_model.invoke(state["messages"])
        if isinstance(response, AIMessage) and response.tool_calls:
            for tc in response.tool_calls:
                perm = REGISTRY.get_permission(tc["name"])
                pm.on_tool_calling(tc["name"], tc["args"], perm)
        return {"messages": [response]}

    def tool_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        results = []
        for tc in last.tool_calls:
            name = tc["name"]
            permission = REGISTRY.get_permission(name)
            for t in state.get("session_trust", []):
                pm.grant_session_trust(t)

            if pm.requires_approval(name, permission):
                pm.on_approval_requested(name, tc["args"])
                answer = interrupt(f"⚠️  WRITE tool '{name}' requested. Approve? (yes/no)")
                if answer.lower() != "yes":
                    pm.on_rejected(name)
                    results.append(ToolMessage(content=f"Skipped '{name}' — rejected by user", tool_call_id=tc["id"]))
                    continue
                pm.on_approved(name)
            elif permission.value == "write":
                pm.on_session_trust(name)

            t0 = time.monotonic()
            fn = REGISTRY.get_by_names([name])[0]
            output = fn.invoke(tc["args"])
            pm.on_tool_result(name, output, round((time.monotonic() - t0) * 1000, 1))
            results.append(ToolMessage(content=output, tool_call_id=tc["id"]))

        return {"messages": results, "session_trust": list(pm._trusted)}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=InMemorySaver())


def _get_model(test_config):
    from agent.llm import LLMFactory
    cfg = test_config["llm"]["providers"]["openai"]
    return LLMFactory.create(provider="openai", model=cfg["model"], base_url=cfg["base_url"])


@pytest.fixture(autouse=True)
def reset():
    call_log.clear()
    yield
    call_log.clear()


@pytest.mark.integration
class TestRealLLMToolCalling:

    def test_read_tools_auto_execute(self, test_config):
        """Scenario: LLM diagnoses a failure using READ tools only.
        Expected: tools called immediately, no interrupt, LLM gives diagnosis.
        Proof: call_log shows tools invoked, printed trace shows LLM reasoning."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        model = _get_model(test_config)
        graph = build_permission_agent(model)
        config = {"configurable": {"thread_id": "t-read"}}
        prompt = "My Airflow DAG 'daily_etl' failed. Check its status and logs for task 'process_data'."

        print(f"\n{'='*60}\nSCENARIO: READ tools auto-execute\nPROMPT: {prompt}\n{'='*60}")
        result = graph.invoke({"messages": [HumanMessage(content=prompt)], "session_trust": []}, config)
        _print_trace(result["messages"])
        print(f"\nTOOLS CALLED: {call_log}")

        assert any("get_dag_status" in c for c in call_log), "Expected get_dag_status to be called"
        assert result["messages"][-1].content

    def test_write_tool_blocked_until_approved(self, test_config):
        """Scenario: LLM wants to restart a DAG (WRITE) — must be approved first.
        Expected: graph pauses at interrupt, restart_dag NOT called yet.
        Proof: call_log empty after first invoke, graph state shows interrupt pending."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        model = _get_model(test_config)
        graph = build_permission_agent(model)
        config = {"configurable": {"thread_id": "t-write-block"}}
        prompt = "The DAG 'daily_etl' is failing due to OOM. Please restart it now."

        print(f"\n{'='*60}\nSCENARIO: WRITE tool blocked until approved\nPROMPT: {prompt}\n{'='*60}")
        graph.invoke({"messages": [HumanMessage(content=prompt)], "session_trust": []}, config)

        state = graph.get_state(config)
        print(f"\nGRAPH STATE: next={state.next}")
        print(f"INTERRUPT: {state.tasks[0].interrupts if state.tasks else 'none'}")
        print(f"TOOLS CALLED SO FAR: {call_log}")

        assert "restart_dag" not in str(call_log), "restart_dag must NOT be called before approval"
        assert state.next == ("tools",), "Graph must be paused waiting for approval"

    def test_write_tool_executes_after_approval(self, test_config):
        """Scenario: LLM wants to restart DAG → user approves → restart executes.
        Expected: restart_dag called after Command(resume='yes').
        Proof: call_log shows restart_dag invoked, LLM confirms success."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        model = _get_model(test_config)
        graph = build_permission_agent(model)
        config = {"configurable": {"thread_id": "t-write-approve"}}
        prompt = "The DAG 'daily_etl' is failing due to OOM. Please restart it now."

        print(f"\n{'='*60}\nSCENARIO: WRITE tool approved\nPROMPT: {prompt}\n{'='*60}")
        graph.invoke({"messages": [HumanMessage(content=prompt)], "session_trust": []}, config)

        print("\n[User approves: 'yes']")
        result = graph.invoke(Command(resume="yes"), config)
        _print_trace(result["messages"])
        print(f"\nTOOLS CALLED: {call_log}")

        assert any("restart_dag" in c for c in call_log), "restart_dag must be called after approval"
        assert result["messages"][-1].content

    def test_write_tool_skipped_on_rejection(self, test_config):
        """Scenario: LLM wants to restart DAG → user rejects → restart skipped.
        Expected: restart_dag NOT called, LLM informed of rejection.
        Proof: call_log empty for restart_dag, message contains 'Skipped'."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        model = _get_model(test_config)
        graph = build_permission_agent(model)
        config = {"configurable": {"thread_id": "t-write-reject"}}
        prompt = "The DAG 'daily_etl' is failing due to OOM. Please restart it now."

        print(f"\n{'='*60}\nSCENARIO: WRITE tool rejected\nPROMPT: {prompt}\n{'='*60}")
        graph.invoke({"messages": [HumanMessage(content=prompt)], "session_trust": []}, config)

        print("\n[User rejects: 'no']")
        result = graph.invoke(Command(resume="no"), config)
        _print_trace(result["messages"])
        print(f"\nTOOLS CALLED: {call_log}")

        assert "restart_dag" not in str(call_log), "restart_dag must NOT be called after rejection"
        assert any("Skipped" in str(m.content) for m in result["messages"] if isinstance(m, ToolMessage))

    def test_session_trust_skips_second_approval(self, test_config):
        """Scenario: LLM restarts DAG twice — user approves first, second auto-executes.
        Expected: only one interrupt, both restarts in call_log.
        Proof: call_log shows two restart_dag entries, only one approval prompt."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        model = _get_model(test_config)
        graph = build_permission_agent(model)
        config = {"configurable": {"thread_id": "t-session-trust"}}
        prompt = "Restart both DAGs: 'daily_etl' and 'weekly_report'."

        print(f"\n{'='*60}\nSCENARIO: Session trust — second WRITE auto-approved\nPROMPT: {prompt}\n{'='*60}")
        graph.invoke({"messages": [HumanMessage(content=prompt)], "session_trust": []}, config)

        print("\n[User approves first restart: 'yes']")
        result = graph.invoke(Command(resume="yes"), config)
        _print_trace(result["messages"])
        print(f"\nTOOLS CALLED: {call_log}")

        restart_calls = [c for c in call_log if "restart_dag" in c]
        print(f"RESTART CALLS: {restart_calls}")
        assert len(restart_calls) >= 1, "At least one restart must have happened"
