"""Simple MCP server for testing — provides a hello tool."""
import logging
logging.disable(logging.INFO)

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("test-server")


@mcp.tool()
def hello(name: str) -> str:
    """Say hello."""
    return f"Hello, {name}!"


if __name__ == "__main__":
    mcp.run(transport="stdio")
