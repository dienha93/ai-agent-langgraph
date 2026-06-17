"""Tests for agent.tools.database."""

from agent.tools.database import query_db, register_database_tools
from agent.tools.base import ToolPermission, ToolRegistry


class TestDatabaseTools:
    def test_select_query_mock(self):
        result = query_db.invoke({"sql": "SELECT * FROM jobs WHERE status='failed'"})
        assert "mock" in result.lower()
        assert "rows" in result.lower()

    def test_non_select_blocked(self):
        result = query_db.invoke({"sql": "DROP TABLE jobs"})
        assert "Only SELECT" in result

    def test_register_permissions(self):
        registry = ToolRegistry()
        register_database_tools(registry)
        assert registry.get_permission("query_db") == ToolPermission.READ
