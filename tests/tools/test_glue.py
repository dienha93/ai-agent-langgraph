"""Tests for agent.tools.glue."""

from agent.tools.glue import get_job_status, get_job_logs, start_glue_job, register_glue_tools
from agent.tools.base import ToolPermission, ToolRegistry


class TestGlueTools:
    def test_get_job_status_mock(self):
        result = get_job_status.invoke({"job_name": "etl_transform"})
        assert "mock" in result.lower()
        assert "etl_transform" in result

    def test_get_job_logs_mock(self):
        result = get_job_logs.invoke({"job_name": "etl_transform", "run_id": "jr_123"})
        assert "mock" in result.lower()
        assert "OutOfMemory" in result or "memory" in result.lower()

    def test_start_glue_job_mock(self):
        result = start_glue_job.invoke({"job_name": "etl_transform"})
        assert "mock" in result.lower()
        assert "Started" in result or "started" in result.lower()

    def test_register_permissions(self):
        registry = ToolRegistry()
        register_glue_tools(registry)
        assert registry.get_permission("get_job_status") == ToolPermission.READ
        assert registry.get_permission("get_job_logs") == ToolPermission.READ
        assert registry.get_permission("start_glue_job") == ToolPermission.WRITE
