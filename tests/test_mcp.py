"""Tests for agent.mcp — validates Task 7: MCP Client Manager."""

import os
import pytest


class TestMCPConfig:
    """MCPManager parses agents.toml MCP server config correctly."""

    def test_parses_stdio_config(self):
        """Input: agents.toml with stdio MCP server
        Expected: MCPManager builds correct MultiServerMCPClient config
        Why: stdio transport requires command + args."""
        from agent.mcp import MCPManager

        config = {
            "docs": {
                "transport": "stdio",
                "command": "python",
                "args": ["./mcp_servers/docs_server.py"],
            }
        }
        mgr = MCPManager(config)
        client_config = mgr.get_client_config(["docs"])
        assert "docs" in client_config
        assert client_config["docs"]["transport"] == "stdio"
        assert client_config["docs"]["command"] == "python"

    def test_parses_http_config(self):
        """Input: agents.toml with HTTP MCP server
        Expected: MCPManager builds correct config with url
        Why: HTTP transport requires url."""
        from agent.mcp import MCPManager

        config = {
            "monitoring": {
                "transport": "http",
                "url": "http://localhost:8000/mcp",
            }
        }
        mgr = MCPManager(config)
        client_config = mgr.get_client_config(["monitoring"])
        assert client_config["monitoring"]["url"] == "http://localhost:8000/mcp"

    def test_env_var_interpolation_in_headers(self):
        """Input: header with ${TOKEN} placeholder, TOKEN=abc123 in env
        Expected: header value is 'Bearer abc123'
        Why: MCP server auth tokens come from env vars, not hardcoded."""
        from agent.mcp import MCPManager

        config = {
            "secure": {
                "transport": "http",
                "url": "http://localhost:9000/mcp",
                "headers": {"Authorization": "Bearer ${TEST_MCP_TOKEN}"},
            }
        }
        with pytest.MonkeyPatch().context() as mp:
            mp.setenv("TEST_MCP_TOKEN", "abc123")
            mgr = MCPManager(config)
            client_config = mgr.get_client_config(["secure"])
            assert client_config["secure"]["headers"]["Authorization"] == "Bearer abc123"

    def test_unknown_server_raises(self):
        """Input: get_client_config(["nonexistent"])
        Expected: KeyError
        Why: Requesting an unconfigured server must fail fast."""
        from agent.mcp import MCPManager

        mgr = MCPManager({})
        with pytest.raises(KeyError):
            mgr.get_client_config(["nonexistent"])

    def test_loads_from_agents_toml(self):
        """Input: load MCP config from real agents.toml
        Expected: MCPManager initializes (even if no servers configured)
        Why: agents.toml is the source of truth for MCP server definitions."""
        from agent.mcp import MCPManager

        mgr = MCPManager.from_agents_toml("agents.toml")
        assert mgr is not None


class TestMCPGracefulFailure:
    """MCPManager handles unavailable servers gracefully."""

    @pytest.mark.asyncio
    async def test_get_tools_returns_empty_on_failure(self):
        """Input: stdio MCP server with nonexistent command
        Expected: returns empty list, logs error, does not raise
        Why: Missing MCP server must not crash the agent startup."""
        from agent.mcp import MCPManager

        config = {
            "broken": {
                "transport": "stdio",
                "command": "nonexistent_command_xyz",
                "args": [],
            }
        }
        mgr = MCPManager(config)
        tools = await mgr.get_tools(["broken"])
        assert tools == []

    @pytest.mark.asyncio
    async def test_probe_servers_logs_summary(self):
        """Input: one broken server
        Expected: probe_servers returns {server: False}, logs mcp_probe_summary
        Why: Startup must report how many servers are reachable without crashing."""
        from agent.mcp import MCPManager

        config = {
            "broken": {
                "transport": "stdio",
                "command": "nonexistent_command_xyz",
                "args": [],
            }
        }
        mgr = MCPManager(config)
        results = await mgr.probe_servers()
        assert results == {"broken": False}
