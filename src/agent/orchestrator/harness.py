"""Generic AgentHarness class — config-driven agent specialization."""

from __future__ import annotations

import time
from typing import Annotated, Callable, Literal

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from typing_extensions import TypedDict, NotRequired

from agent.config import AgentConfig
from agent.core.logging import AgentLogger
from agent.core.permissions import PermissionManager
from agent.tools.base import ToolPermission, ToolRegistry


class HarnessState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    session_trust: NotRequired[list[str]]
    result: NotRequired[str]  # Structured summary of actions taken


class AgentHarness:
    """Generic, config-driven agent. One class, many instances.

    All dependencies are optional for safe testing:
    - tool_registry: None → no tools
    - llm: None → use llm_responses (test mode)
    - memory_store: None → no knowledge injection
    - mcp_manager: None → no MCP tools
    - llm_responses: list → simulated LLM for tests (no real API)
    """

    def __init__(
        self,
        config: AgentConfig,
        tool_registry: ToolRegistry | None = None,
        llm=None,
        memory_store=None,
        mcp_manager=None,
        skill_manager=None,
        llm_responses: list | None = None,
    ) -> None:
        self.config = config
        self._logger = AgentLogger(agent_name=config.name)
        self._pm = PermissionManager(logger=self._logger)
        self._memory_store = memory_store
        self._skill_manager = skill_manager

        # --- Resolve built-in tools from registry ---
        self.tools: list = []
        self._tool_permissions: dict[str, ToolPermission] = {}
        if tool_registry and config.tools:
            for name in config.tools:
                try:
                    self.tools.append(tool_registry.get_by_names([name])[0])
                    self._tool_permissions[name] = tool_registry.get_permission(name)
                except KeyError:
                    self._logger.error("tool_not_registered", tool=name)

        # --- Add load_skill tool if skills available (READ — auto-executes) ---
        if skill_manager and skill_manager.skill_count > 0:
            skill_tool = skill_manager.as_tool()
            self.tools.append(skill_tool)
            self._tool_permissions[skill_tool.name] = ToolPermission.READ
            self._logger.thinking(
                "skills_available",
                count=skill_manager.skill_count,
                names=list(skill_manager._skills.keys()),
            )

        # --- Merge MCP tools (optional) ---
        # MCP tools default to READ permission unless overridden
        if mcp_manager and config.mcp_servers:
            import asyncio
            try:
                mcp_tools = asyncio.run(mcp_manager.get_tools(config.mcp_servers))
                for t in mcp_tools:
                    self.tools.append(t)
                    self._tool_permissions[t.name] = ToolPermission.READ
            except Exception as e:
                self._logger.error("mcp_tools_load_failed", exc=e)

        # --- LLM or simulated responses for testing ---
        self._llm = llm
        self._llm_responses = llm_responses or []
        self._response_idx = {"i": 0}

        self._graph = self._build_graph()

    def _build_graph(self):
        pm = self._pm
        logger = self._logger
        tools = self.tools
        tool_map = {t.name: t for t in tools}
        tool_permissions = self._tool_permissions
        memory_store = self._memory_store
        skill_manager = self._skill_manager
        llm = self._llm
        responses = self._llm_responses
        idx = self._response_idx
        agent_cfg = self.config  # renamed to avoid shadowing RunnableConfig param

        # Pre-build skill catalog (injected once into every system prompt)
        skill_catalog = skill_manager.get_catalog_prompt() if skill_manager else ""

        def agent_node(state: HarnessState, config: RunnableConfig) -> dict:
            # Restore session trust from state
            for trusted in state.get("session_trust", []):
                pm.grant_session_trust(trusted)

            # Bind thread_id to logger from LangGraph config
            thread_id = config.get("configurable", {}).get("thread_id", "") if config else ""
            bound_logger = logger._log.bind(thread_id=thread_id) if thread_id else logger._log
            bound_logger.info("thinking", message="invoking LLM")

            # --- Knowledge injection from Mem0 (optional) ---
            knowledge_context = ""
            if memory_store and agent_cfg.memory_agent_id:
                try:
                    last_user = next(
                        (m.content for m in reversed(state["messages"])
                         if hasattr(m, "type") and m.type == "human"), ""
                    )
                    if last_user:
                        chunks = memory_store.search_knowledge(
                            last_user, agent_id=agent_cfg.memory_agent_id, top_k=3
                        )
                        if chunks:
                            knowledge_context = "\n\nRelevant knowledge:\n" + "\n".join(chunks)
                except Exception as e:
                    logger.error("knowledge_retrieval_failed", exc=e)

            # Build messages with system prompt + knowledge + skill catalog
            system_content = agent_cfg.system_prompt + knowledge_context
            if skill_catalog:
                system_content += "\n\n" + skill_catalog
            msgs = [SystemMessage(content=system_content)] + list(state["messages"])

            # --- LLM call ---
            if llm is not None:
                bound = llm.bind_tools(tools) if tools else llm
                response = bound.invoke(msgs)
            elif idx["i"] < len(responses):
                response = responses[idx["i"]]
                idx["i"] += 1
            else:
                response = AIMessage(content="(no more responses)")

            if isinstance(response, AIMessage) and response.tool_calls:
                for tc in response.tool_calls:
                    perm = tool_permissions.get(tc["name"], ToolPermission.READ)
                    pm.on_tool_calling(tc["name"], tc["args"], perm)

            return {"messages": [response]}

        def tool_node(state: HarnessState) -> dict:
            last = state["messages"][-1]
            results = []
            for tc in last.tool_calls:
                name = tc["name"]
                perm = tool_permissions.get(name, ToolPermission.READ)

                # Permission check
                if pm.requires_approval(name, perm):
                    pm.on_approval_requested(name, tc["args"])
                    answer = interrupt(f"Approve '{name}'? (yes/no)")
                    if answer.lower() != "yes":
                        pm.on_rejected(name)
                        results.append(ToolMessage(
                            content=f"Skipped '{name}' — rejected by user",
                            tool_call_id=tc["id"],
                        ))
                        continue
                    pm.on_approved(name)
                elif perm == ToolPermission.WRITE:
                    pm.on_session_trust(name)

                # Execute tool with error handling
                fn = tool_map.get(name)
                if fn is None:
                    output = f"Tool '{name}' not found"
                    logger.error("tool_not_found", tool=name)
                else:
                    t0 = time.monotonic()
                    try:
                        output = fn.invoke(tc["args"])
                        # Detect skill activation and log with agent context
                        if name == "load_skill" and "skill_content" in str(output):
                            logger.skill_activated(tc["args"].get("name", "unknown"))
                    except Exception as e:
                        output = f"Tool '{name}' failed: {e}"
                        logger.error("tool_execution_failed", tool=name, exc=e)
                    pm.on_tool_result(name, str(output), round((time.monotonic() - t0) * 1000, 1))

                results.append(ToolMessage(content=str(output), tool_call_id=tc["id"]))

            return {"messages": results, "session_trust": list(pm._trusted)}

        def should_continue(state: HarnessState) -> Literal["tools", "__end__"]:
            last = state["messages"][-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                return "tools"
            summary = last.content[:100] if last.content else "done"
            logger.completed(summary)
            return "__end__"

        builder = StateGraph(HarnessState)
        builder.add_node("agent", agent_node)
        builder.add_node("tools", tool_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", should_continue)
        builder.add_edge("tools", "agent")
        return builder.compile(checkpointer=InMemorySaver())

    def invoke(self, state: dict, config: dict | None = None) -> dict:
        return self._graph.invoke(state, config)

    def get_state(self, config: dict):
        return self._graph.get_state(config)

    def as_node(self) -> Callable:
        """Return a callable usable as a node in the orchestrator graph."""
        def node_fn(state: dict) -> dict:
            return self._graph.invoke(state)
        return node_fn
