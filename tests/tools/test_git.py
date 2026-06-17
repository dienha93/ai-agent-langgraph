"""Tests for agent.tools.git."""

import pytest

from agent.tools.git import git_diff, git_changed_files, git_show_file, git_log, register_git_tools
from agent.tools.base import ToolPermission, ToolRegistry


class TestGitTools:
    def test_git_diff_runs(self):
        """git_diff returns output (we're in a git repo)."""
        result = git_diff.invoke({"ref": "HEAD~1"})
        # Either shows a diff or "No changes" — should not error
        assert isinstance(result, str)
        assert "Error: git is not installed" not in result

    def test_git_changed_files_runs(self):
        result = git_changed_files.invoke({"ref": "HEAD~1"})
        assert isinstance(result, str)

    def test_git_show_file_current(self):
        """Can show a file that exists at HEAD."""
        import os
        cwd = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        result = git_show_file.invoke({"path": "pyproject.toml", "ref": "HEAD", "cwd": cwd})
        if "not a git repository" in result:
            pytest.skip("Not a git repository")
        assert "ai-agent-langgraph" in result or "project" in result

    def test_git_show_file_not_found(self):
        result = git_show_file.invoke({"path": "nonexistent_xyz.txt", "ref": "HEAD"})
        assert "Error" in result or "not found" in result.lower()

    def test_git_log_runs(self):
        result = git_log.invoke({"n": 5})
        assert isinstance(result, str)
        # Should have at least one commit line
        assert len(result) > 0

    def test_register_permissions(self):
        registry = ToolRegistry()
        register_git_tools(registry)
        assert registry.get_permission("git_diff") == ToolPermission.READ
        assert registry.get_permission("git_changed_files") == ToolPermission.READ
        assert registry.get_permission("git_show_file") == ToolPermission.READ
        assert registry.get_permission("git_log") == ToolPermission.READ
