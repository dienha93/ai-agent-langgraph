"""Orchestrator graph with plan cache, verification, replan, and advanced features.

Architecture:
- Plan cache node: searches long-term memory (cached to avoid repeated searches)
- Supervisor node: langgraph-supervisor with retry policy for transient failures
- Verification node: diagnostics re-checks fix worked
- Replan node: different strategy on failure (max 2 retries)
- RemainingSteps: graceful degradation before hitting recursion limit

Flow: plan_cache → supervisor → route → (verify/end) → (save_plan/replan/end)
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.providers.checkpointer import get_checkpointer

_DB_PATH = ".data/checkpoints.db"


def _get_checkpointer():
    """Get a persistent checkpointer from configuration."""
    return get_checkpointer("sqlite", db_path=_DB_PATH)
from langgraph.graph import END, START, StateGraph
from langgraph.types import CachePolicy, RetryPolicy
from langchain.agents import create_agent
from langgraph_supervisor import create_supervisor

from agent.config import load_agents_config
from agent.core.logging import AgentLogger
from agent.state import OrchestratorState

logger = AgentLogger(agent_name="orchestrator")

MAX_REPLAN_ATTEMPTS = 2


def _build_supervisor_prompt(agents_config: dict, description: str = "") -> str:
    """Build supervisor system prompt dynamically from configured agents."""
    from agent.orchestrator.supervisor import build_supervisor_prompt
    return build_supervisor_prompt(agents_config, description)


def _get_app_description() -> str:
    """Get app description from config for the supervisor prompt."""
    from agent.orchestrator.supervisor import get_app_description
    return get_app_description()


def _build_shared_deps():
    """Build LLM, tools, skills — shared across all agents."""
    from agent.config import Settings
    from agent.providers.llm import LLMFactory
    from agent.extensions.skills import SkillManager
    from agent.tools.base import ToolRegistry
    from agent.tools.filesystem import register_filesystem_tools
    from agent.tools.search import register_search_tools
    from agent.tools.airflow import register_airflow_tools
    from agent.tools.glue import register_glue_tools
    from agent.tools.databricks import register_databricks_tools
    from agent.tools.database import register_database_tools
    from agent.tools.git import register_git_tools

    settings = Settings(_env_file=None, _cli_parse_args=False)
    llm = LLMFactory.create(provider=settings.llm.provider, model=settings.llm.model, **settings.llm.options)
    skills = SkillManager(settings.skills.path)

    registry = ToolRegistry()
    register_filesystem_tools(registry)
    register_search_tools(registry)
    register_airflow_tools(registry)
    register_glue_tools(registry)
    register_databricks_tools(registry)
    register_database_tools(registry)
    register_git_tools(registry)

    return llm, skills, registry


def _get_tools(registry, skills, tool_names: list[str]) -> list:
    """Get tools from registry, skip unregistered gracefully."""
    tools = []
    for name in tool_names:
        try:
            tools.extend(registry.get_by_names([name]))
        except KeyError:
            pass
    if skills and skills.skill_count > 0:
        tools.append(skills.as_tool())
    return tools


def _try_get_memory_store():
    """Try to create MemoryStore, return None if unavailable."""
    try:
        from agent.providers.memory import MemoryStore
        return MemoryStore()
    except Exception:
        return None


def _build_dspy_agent(name: str, cfg, tools: list):
    """Build a LangGraph-compatible agent node powered by DSPy.
    
    Returns a compiled graph that the supervisor can delegate to,
    or None if DSPy setup fails.
    """
    try:
        from agent.providers.dspy.module_factory import ModuleFactory
        from agent.providers.dspy.signature_factory import SignatureFactory
        from agent.providers.dspy.tool_adapter import DSPyToolAdapter
        from pathlib import Path
        import dspy

        # Build signature from config
        dspy_cfg = cfg.dspy
        sig = SignatureFactory.from_config({
            "signature": dspy_cfg.signature,
            "instruction": dspy_cfg.instruction or cfg.system_prompt,
            "fields": [{"name": f.name, "description": f.description} for f in dspy_cfg.fields],
        })

        # Convert tools for react mode
        kwargs = {}
        if dspy_cfg.module == "react" and tools:
            dspy_tools = DSPyToolAdapter.wrap_many(tools)
            kwargs["tools"] = dspy_tools

        # Create module
        module = ModuleFactory.create(dspy_cfg.module, sig, **kwargs)

        # Load compiled if available
        save_path = f"compiled/{name}_optimized.json"
        if Path(save_path).exists():
            module.load(save_path)
            logger.info("dspy_loaded_compiled", agent=name, path=save_path)

        # Wrap as a LangGraph-compatible agent using create_agent with a DSPy-based tool
        from langchain_core.tools import tool as lc_tool

        @lc_tool
        def dspy_invoke(**inputs) -> str:
            """Process the request using the optimized DSPy module."""
            result = module(**inputs)
            # Collect all output fields
            parts = []
            for key in result.keys():
                val = getattr(result, key, None)
                if val:
                    parts.append(f"{key}: {val}")
            return "\n".join(parts) if parts else str(result)

        dspy_invoke.name = f"dspy_{name}"
        dspy_invoke.description = cfg.description

        # Create a standard agent that has the DSPy module as its primary tool
        from langchain.agents import create_agent
        from agent.providers.llm import LLMFactory
        from agent.config import Settings
        settings = Settings(_env_file=None, _cli_parse_args=False)
        agent_llm = LLMFactory.create(provider=settings.llm.provider, model=settings.llm.model, **settings.llm.options)

        return create_agent(
            model=agent_llm,
            tools=[dspy_invoke] + tools,
            name=name,
            system_prompt=cfg.system_prompt,
        )
    except Exception as e:
        logger.error("dspy_agent_build_failed", agent=name, exc=e)
        return None


def build_orchestrator(agents_config_path: str = "agents.toml"):
    """Build orchestrator with plan cache, verification, and replan.

    Graph flow:
      START → plan_cache → supervisor → route_after_supervisor → END
                                                               → verify → route_after_verify → END
                                                                                             → replan → supervisor
    """
    try:
        agents_config = load_agents_config(agents_config_path)
    except Exception:
        agents_config = {}

    try:
        llm, skills, registry = _build_shared_deps()
    except Exception:
        llm = None

    if llm is None or not agents_config:
        builder = StateGraph(OrchestratorState)

        def stub_node(state):
            return {"messages": [AIMessage(content="No LLM configured.")]}

        builder.add_node("stub", stub_node)
        builder.add_edge(START, "stub")
        builder.add_edge("stub", END)
        return builder.compile(checkpointer=_get_checkpointer())

    # Build agents — per-agent LLM override or fall back to global
    agents = []
    for name, cfg in agents_config.items():
        tools = _get_tools(registry, None, cfg.tools)
        if cfg.llm_model:
            agent_llm = LLMFactory.create(
                provider=cfg.llm_provider or settings.llm.provider,
                model=cfg.llm_model,
                **cfg.llm_options
            )
        else:
            agent_llm = llm
        
        # DSPy-powered agent: if [dspy] block is configured, use DSPy module
        if cfg.dspy and cfg.dspy.enabled and cfg.dspy.signature:
            agent_node = _build_dspy_agent(name, cfg, tools)
            if agent_node:
                agents.append(agent_node)
                continue
        
        agents.append(create_agent(model=agent_llm, tools=tools, name=name, system_prompt=cfg.system_prompt))

    # Build supervisor subgraph — skill catalog goes here only
    skill_catalog = skills.get_catalog_prompt() if skills else ""
    supervisor_prompt = _build_supervisor_prompt(agents_config, description=_get_app_description())
    if skill_catalog:
        supervisor_prompt += f"\n\n{skill_catalog}"
    supervisor_workflow = create_supervisor(
        agents=agents,
        model=llm,
        prompt=supervisor_prompt,
        output_mode="last_message",
    )
    supervisor_graph = supervisor_workflow.compile()

    # Memory store (may be None if no API key)
    memory = _try_get_memory_store()

    # --- Graph nodes ---

    def plan_cache_node(state: OrchestratorState) -> dict:
        """Search long-term memory for a cached plan before asking LLM."""
        if not memory:
            return {}

        user_msg = next(
            (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            "",
        )
        if not user_msg:
            return {}

        try:
            plans = memory.search_plans(user_msg, top_k=1)
        except Exception:
            return {}

        if plans and plans[0].get("score", 0) > 0.75:
            cached = plans[0]
            hint = (
                f"CACHED PLAN AVAILABLE (from past successful resolution):\n"
                f"{cached['memory']}\n\n"
                f"Execute this plan. Delegate to agents as specified."
            )
            return {"messages": [SystemMessage(content=hint)]}
        return {}

    def supervisor_node(state: OrchestratorState) -> dict:
        """Run the langgraph-supervisor with conversation compaction."""
        messages = state["messages"]
        
        # Compact history if too long (keep last 6 messages + summary of older ones)
        MAX_HISTORY = 6
        if len(messages) > MAX_HISTORY:
            old_messages = messages[:-MAX_HISTORY]
            recent_messages = messages[-MAX_HISTORY:]
            
            # Summarize old messages into a single system message
            summary_parts = []
            for m in old_messages:
                if isinstance(m, HumanMessage):
                    summary_parts.append(f"User: {m.content[:100]}")
                elif isinstance(m, AIMessage) and m.content and not m.content.startswith(("Successfully transferred", "Transferring back")):
                    summary_parts.append(f"Agent: {m.content[:150]}")
            
            if summary_parts:
                summary = SystemMessage(content=f"[Conversation summary]\n" + "\n".join(summary_parts[-5:]))
                messages = [summary] + recent_messages
            else:
                messages = recent_messages
        
        result = supervisor_graph.invoke({"messages": messages})
        # Return only new messages (not the input ones)
        new_msgs = result["messages"][len(state["messages"]):]
        return {"messages": new_msgs} if new_msgs else {"messages": result["messages"][-1:]}

    def verify_node(state: OrchestratorState) -> dict:
        """Ask diagnostics to verify the fix actually worked."""
        verify_msg = (
            "Verify: Check if the previously applied fix resolved the issue. "
            "Look for evidence of success (no errors in logs, task completed, etc). "
            "Respond with VERIFIED if the fix worked, or FAILED with reason if not."
        )
        result = supervisor_graph.invoke({
            "messages": state["messages"] + [HumanMessage(content=verify_msg)]
        })
        new_msgs = result["messages"][len(state["messages"]) + 1:]
        return {"messages": new_msgs} if new_msgs else {"messages": result["messages"][-1:]}

    def replan_node(state: OrchestratorState) -> dict:
        """Generate a different strategy after verification failure."""
        replan_count = state.get("replan_count", 0)
        replan_msg = (
            f"PREVIOUS PLAN FAILED (attempt {replan_count + 1} of {MAX_REPLAN_ATTEMPTS}). "
            f"The fix did not resolve the issue. "
            f"Generate a COMPLETELY DIFFERENT approach. Do NOT repeat the same steps. "
            f"Consider alternative root causes or different remediation strategies."
        )
        return {
            "messages": [HumanMessage(content=replan_msg)],
            "replan_count": replan_count + 1,
        }

    def save_plan_node(state: OrchestratorState) -> dict:
        """Save successful plan to memory after verification passes."""
        if not memory:
            return {}
        user_msg = next(
            (m.content for m in state["messages"] if isinstance(m, HumanMessage)),
            "",
        )
        # Extract the resolution from conversation
        ai_msgs = [m.content for m in state["messages"] if isinstance(m, AIMessage) and m.content]
        resolution = ai_msgs[-1] if ai_msgs else ""
        if user_msg and resolution:
            try:
                memory.save_plan(
                    problem_pattern=user_msg[:200],
                    plan={"resolution_summary": resolution[:500]},
                )
            except Exception:
                pass
        return {}

    # --- Routing logic ---

    def route_after_supervisor(state: OrchestratorState) -> Literal["verify", "__end__"]:
        """Decide if verification is needed. Also checks remaining_steps for graceful stop."""
        # Graceful degradation: if near recursion limit, stop
        remaining = state.get("remaining_steps", 25)
        if remaining <= 2:
            return "__end__"

        last_msg = state["messages"][-1] if state["messages"] else None
        if not last_msg or not isinstance(last_msg, AIMessage):
            return "__end__"

        content = (last_msg.content or "").lower()
        fix_indicators = ["applied", "executed", "fixed", "restarted", "cleared", "increased", "updated"]
        if any(word in content for word in fix_indicators):
            return "verify"
        return "__end__"

    def route_after_verify(state: OrchestratorState) -> Literal["save_plan", "replan", "__end__"]:
        """After verification: save plan (pass), replan (fail), or end (max retries/recursion)."""
        # Graceful degradation
        remaining = state.get("remaining_steps", 25)
        if remaining <= 2:
            return "__end__"

        last_msg = state["messages"][-1] if state["messages"] else None
        content = (last_msg.content or "").lower() if last_msg else ""

        if "verified" in content or "success" in content or "resolved" in content:
            return "save_plan"

        replan_count = state.get("replan_count", 0)
        if replan_count >= MAX_REPLAN_ATTEMPTS:
            return "__end__"
        return "replan"

    # --- Build graph ---

    builder = StateGraph(OrchestratorState)

    builder.add_node("plan_cache", plan_cache_node, cache_policy=CachePolicy())
    builder.add_node(
        "supervisor", supervisor_node,
        retry_policy=RetryPolicy(max_attempts=3),
    )
    builder.add_node("verify", verify_node)
    builder.add_node("replan", replan_node)
    builder.add_node("save_plan", save_plan_node)

    builder.add_edge(START, "plan_cache")
    builder.add_edge("plan_cache", "supervisor")
    builder.add_conditional_edges("supervisor", route_after_supervisor)
    builder.add_conditional_edges("verify", route_after_verify)
    builder.add_edge("replan", "supervisor")
    builder.add_edge("save_plan", END)

    return builder.compile(checkpointer=_get_checkpointer())
