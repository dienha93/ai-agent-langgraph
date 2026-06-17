"""Database query tools.

Tools: query_db (READ). Uses DATABASE_URL env var. Graceful fallback if unavailable.
"""

from __future__ import annotations

import os

from langchain_core.tools import tool

from agent.tools.base import ToolPermission, ToolRegistry

DATABASE_URL = os.getenv("DATABASE_URL", "")


@tool
def query_db(sql: str) -> str:
    """Execute a read-only SQL query and return results. Only SELECT allowed."""
    if not sql.strip().upper().startswith("SELECT"):
        return "Error: Only SELECT queries are allowed (read-only)."
    if not DATABASE_URL:
        return f"[mock] Query: {sql}\nResults: 3 rows returned. Sample: {{id: 1, status: 'failed', error: 'OOM'}}"
    try:
        import sqlalchemy
        engine = sqlalchemy.create_engine(DATABASE_URL)
        with engine.connect() as conn:
            result = conn.execute(sqlalchemy.text(sql))
            rows = [dict(r._mapping) for r in result.fetchmany(20)]
            return f"{len(rows)} rows: {rows}"
    except Exception as e:
        return f"Error executing query: {e}"


def register_database_tools(registry: ToolRegistry) -> None:
    """Register database tools with default permissions."""
    registry.register("query_db", ToolPermission.READ, query_db)
