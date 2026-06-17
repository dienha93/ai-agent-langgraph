"""Tests for agent.tools.databricks."""

from agent.tools.databricks import get_cluster_info, get_job_run_status, restart_cluster, register_databricks_tools
from agent.tools.base import ToolPermission, ToolRegistry


class TestDatabricksTools:
    def test_get_cluster_info_mock(self):
        result = get_cluster_info.invoke({"cluster_id": "0531-abc-def"})
        assert "mock" in result.lower()
        assert "0531-abc-def" in result

    def test_get_job_run_status_mock(self):
        result = get_job_run_status.invoke({"run_id": "12345"})
        assert "mock" in result.lower()
        assert "12345" in result

    def test_restart_cluster_mock(self):
        result = restart_cluster.invoke({"cluster_id": "0531-abc-def"})
        assert "mock" in result.lower()
        assert "Restarting" in result or "restart" in result.lower()

    def test_register_permissions(self):
        registry = ToolRegistry()
        register_databricks_tools(registry)
        assert registry.get_permission("get_cluster_info") == ToolPermission.READ
        assert registry.get_permission("get_job_run_status") == ToolPermission.READ
        assert registry.get_permission("restart_cluster") == ToolPermission.WRITE
