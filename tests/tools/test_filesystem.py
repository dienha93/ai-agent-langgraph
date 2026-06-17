"""Tests for agent.tools.filesystem — Kiro-compatible tool names."""

import pytest
from pathlib import Path


class TestFsRead:
    def test_read_file(self, tmp_path):
        """Input: fs_read(path) on a text file
        Expected: returns file content with header showing line range
        Why: Same interface as Kiro fs_read — line-range aware."""
        f = tmp_path / "test.txt"
        f.write_text("line1\nline2\nline3\n")
        from agent.tools.filesystem import fs_read
        result = fs_read.invoke({"path": str(f)})
        assert "line1" in result
        assert "line2" in result

    def test_read_with_offset_and_limit(self, tmp_path):
        """Input: fs_read(path, offset=1, limit=1)
        Expected: returns only line 2
        Why: Token efficiency — read only needed lines, not whole file."""
        f = tmp_path / "big.txt"
        f.write_text("\n".join(f"line{i}" for i in range(10)))
        from agent.tools.filesystem import fs_read
        result = fs_read.invoke({"path": str(f), "offset": 1, "limit": 1})
        assert "line1" in result
        assert "line2" not in result

    def test_read_directory(self, tmp_path):
        """Input: fs_read(directory_path)
        Expected: returns directory listing
        Why: Same as Kiro fs_read Directory mode."""
        (tmp_path / "a.txt").write_text("a")
        (tmp_path / "b.txt").write_text("b")
        from agent.tools.filesystem import fs_read
        result = fs_read.invoke({"path": str(tmp_path)})
        assert "a.txt" in result
        assert "b.txt" in result

    def test_missing_file(self, tmp_path):
        """Input: fs_read on nonexistent path
        Expected: error message, no exception
        Why: Graceful failure."""
        from agent.tools.filesystem import fs_read
        result = fs_read.invoke({"path": str(tmp_path / "missing.txt")})
        assert "does not exist" in result


class TestFsWrite:
    def test_write_file(self, tmp_path):
        """Input: fs_write(path, content)
        Expected: file created with content, returns confirmation
        Why: Same as Kiro fs_write."""
        from agent.tools.filesystem import fs_write
        path = str(tmp_path / "out.txt")
        result = fs_write.invoke({"path": path, "content": "hello world"})
        assert "Written" in result
        assert Path(path).read_text() == "hello world"

    def test_creates_parent_dirs(self, tmp_path):
        """Input: fs_write to nested path that doesn't exist
        Expected: creates parent dirs and writes file
        Why: Kiro fs_write creates parent directories automatically."""
        from agent.tools.filesystem import fs_write
        path = str(tmp_path / "a" / "b" / "c.txt")
        fs_write.invoke({"path": path, "content": "nested"})
        assert Path(path).read_text() == "nested"


class TestExecuteBash:
    def test_runs_command(self):
        """Input: execute_bash("echo hello")
        Expected: returns "hello"
        Why: Same as Kiro execute_bash."""
        from agent.tools.filesystem import execute_bash
        result = execute_bash.invoke({"command": "echo hello"})
        assert "hello" in result

    def test_nonzero_exit_shows_code(self):
        """Input: execute_bash("exit 1")
        Expected: output contains "Exit 1"
        Why: Non-zero exit must be visible to agent for error handling."""
        from agent.tools.filesystem import execute_bash
        result = execute_bash.invoke({"command": "exit 1"})
        assert "Exit 1" in result

    def test_working_dir(self, tmp_path):
        """Input: execute_bash("pwd", working_dir=tmp_path)
        Expected: output contains tmp_path
        Why: working_dir parameter same as Kiro — use instead of cd."""
        from agent.tools.filesystem import execute_bash
        result = execute_bash.invoke({"command": "pwd", "working_dir": str(tmp_path)})
        assert str(tmp_path) in result


class TestFilesystemRegistry:
    def test_permissions(self):
        """Input: register_filesystem_tools(registry)
        Expected: fs_read=READ, fs_write=WRITE, execute_bash=WRITE
        Why: READ tools auto-execute, WRITE tools require approval."""
        from agent.tools.base import ToolRegistry, ToolPermission
        from agent.tools.filesystem import register_filesystem_tools
        registry = ToolRegistry()
        register_filesystem_tools(registry)
        assert registry.get_permission("fs_read") == ToolPermission.READ
        assert registry.get_permission("fs_write") == ToolPermission.WRITE
        assert registry.get_permission("execute_bash") == ToolPermission.WRITE
