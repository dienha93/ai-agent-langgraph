"""DSPy MCP Adapter — converts MCP server tools into dspy.Tool objects."""

import asyncio

import dspy

from agent.extensions.mcp import MCPManager


class MCPToolAdapter:
    """Wraps MCP server tools as dspy.Tool objects."""

    @staticmethod
    def from_mcp_manager(mcp_manager: MCPManager, server_names: list[str]) -> list[dspy.Tool]:
        """Load tools from MCP servers and wrap as dspy.Tool.

        Args:
            mcp_manager: Configured MCPManager instance
            server_names: List of MCP server names to load tools from

        Returns:
            List of dspy.Tool objects
        """
        try:
            lc_tools = asyncio.run(mcp_manager.get_tools(server_names))
        except Exception:
            return []

        dspy_tools = []
        for tool in lc_tools:
            name = tool.name
            desc = tool.description or ""

            def make_invoke(t):
                def invoke(**kwargs) -> str:
                    return t.invoke(kwargs)
                invoke.__name__ = t.name
                invoke.__doc__ = t.description or ""
                return invoke

            dspy_tools.append(dspy.Tool(make_invoke(tool), name=name, desc=desc))

        return dspy_tools
