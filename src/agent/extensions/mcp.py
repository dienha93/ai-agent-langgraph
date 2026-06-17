"""MCP client manager — all transports (stdio, HTTP, SSE)."""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger("mcp")

_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _interpolate(value: str) -> str:
    """Replace ${VAR_NAME} with environment variable values."""
    return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)


def _interpolate_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: _interpolate(v) for k, v in headers.items()}


class MCPManager:
    """Manages MCP server connections and tool loading.

    Supports all MCP transports: stdio, streamable HTTP, legacy SSE.
    Configured statically from agents.toml [mcp_servers] section.
    """

    def __init__(self, server_configs: dict[str, dict]) -> None:
        self._configs = server_configs

    @classmethod
    def from_agents_toml(cls, path: str = "agents.toml") -> MCPManager:
        """Load MCP server definitions from agents.toml."""
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return cls(data.get("mcp_servers", {}))

    def get_client_config(self, server_names: list[str]) -> dict[str, dict]:
        """Build MultiServerMCPClient config dict for the given server names.

        Raises KeyError if a server name is not configured.
        """
        result = {}
        for name in server_names:
            if name not in self._configs:
                raise KeyError(f"MCP server '{name}' not configured")
            cfg = dict(self._configs[name])
            if "headers" in cfg:
                cfg["headers"] = _interpolate_headers(cfg["headers"])
            result[name] = cfg
        return result

    async def get_tools(self, server_names: list[str]) -> list:
        """Load LangChain-compatible tools from the given MCP servers."""
        from langchain_mcp_adapters.client import MultiServerMCPClient

        try:
            client_config = self.get_client_config(server_names)
        except KeyError as e:
            logger.error("mcp_config_error", error=str(e))
            return []

        try:
            client = MultiServerMCPClient(client_config)
            return await client.get_tools()
        except Exception as e:
            logger.error("mcp_connection_failed", servers=server_names, error=str(e))
            return []

    async def probe_servers(self) -> dict[str, bool]:
        """Probe each configured server: try to connect and load tools.

        Returns dict of {server_name: success}.
        Logs a summary: total configured, total reachable.
        """
        from langchain_mcp_adapters.client import MultiServerMCPClient

        results: dict[str, bool] = {}

        for name, cfg in self._configs.items():
            try:
                client = MultiServerMCPClient({name: cfg})
                tools = await client.get_tools()
                results[name] = True
                logger.debug("mcp_server_ok", server=name, tools=len(tools))
            except Exception as e:
                results[name] = False
                logger.warning("mcp_server_failed", server=name, error=str(e)[:100])

        total = len(results)
        reachable = sum(results.values())
        logger.debug("mcp_probe_summary", total=total, reachable=reachable, failed=total - reachable)
        return results
