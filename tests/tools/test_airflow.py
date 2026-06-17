"""Tests for agent.tools.airflow."""

from agent.tools.airflow import check_dag_status, get_task_logs, trigger_dag, clear_task, register_airflow_tools
from agent.tools.base import ToolPermission, ToolRegistry


class TestAirflowTools:
    def test_check_dag_status_mock(self):
        """Without AIRFLOW_BASE_URL, returns mock response."""
        result = check_dag_status.invoke({"dag_id": "etl_daily"})
        assert "etl_daily" in result
        assert "mock" in result.lower()

    def test_get_task_logs_mock(self):
        result = get_task_logs.invoke({"dag_id": "etl_daily", "run_id": "run_1", "task_id": "extract"})
        assert "mock" in result.lower()
        assert "OOM" in result or "extract" in result

    def test_trigger_dag_mock(self):
        result = trigger_dag.invoke({"dag_id": "etl_daily"})
        assert "mock" in result.lower()
        assert "Triggered" in result or "triggered" in result.lower()

    def test_clear_task_mock(self):
        result = clear_task.invoke({"dag_id": "etl_daily", "run_id": "run_1", "task_id": "load"})
        assert "mock" in result.lower()
        assert "Cleared" in result or "cleared" in result.lower()

    def test_register_permissions(self):
        registry = ToolRegistry()
        register_airflow_tools(registry)
        assert registry.get_permission("check_dag_status") == ToolPermission.READ
        assert registry.get_permission("get_task_logs") == ToolPermission.READ
        assert registry.get_permission("trigger_dag") == ToolPermission.WRITE
        assert registry.get_permission("clear_task") == ToolPermission.WRITE
