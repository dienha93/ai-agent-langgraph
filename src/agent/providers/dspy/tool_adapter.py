"""DSPy Tool Adapter — wraps platform tools into dspy.Tool objects."""

import dspy

from agent.tools.base import ToolRegistry


class DSPyToolAdapter:
    """Wraps LangChain/platform tools into dspy.Tool objects."""

    @staticmethod
    def wrap(langchain_tool) -> dspy.Tool:
        """Convert a single LangChain tool to a dspy.Tool."""
        name = langchain_tool.name
        desc = langchain_tool.description or ""

        def invoke(**kwargs) -> str:
            return langchain_tool.invoke(kwargs)

        invoke.__name__ = name
        invoke.__doc__ = desc
        return dspy.Tool(invoke, name=name, desc=desc)

    @staticmethod
    def wrap_many(tools: list) -> list[dspy.Tool]:
        """Convert a list of LangChain tools to dspy.Tool list."""
        return [DSPyToolAdapter.wrap(t) for t in tools]

    @staticmethod
    def from_registry(registry: ToolRegistry, tool_names: list[str]) -> list[dspy.Tool]:
        """Resolve tool names from registry and wrap as dspy.Tool."""
        lc_tools = []
        for name in tool_names:
            try:
                lc_tools.extend(registry.get_by_names([name]))
            except KeyError:
                pass
        return DSPyToolAdapter.wrap_many(lc_tools)
