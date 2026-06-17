"""File system tools — same names as Kiro CLI built-ins for compatibility.

Tools: fs_read (READ), fs_write (WRITE), execute_bash (WRITE)
Token efficiency: line ranges, truncation, structured output.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from langchain_core.tools import tool

from agent.tools.base import ToolRegistry, ToolPermission

_MAX_LINES = 200
_MAX_OUTPUT_CHARS = 2000


@tool
def fs_read(path: str, offset: int = 0, limit: int = _MAX_LINES) -> str:
    """Read a file or list a directory. Same interface as Kiro fs_read.

    For files: returns lines[offset:offset+limit] (token-efficient).
    For directories: returns directory listing.
    Use offset/limit to read large files in chunks."""
    p = Path(path)
    if not p.exists():
        return f"Error: '{path}' does not exist"

    if p.is_dir():
        entries = sorted(p.iterdir())
        lines = [f"{'[DIR] ' if e.is_dir() else '      '}{e.name}" for e in entries]
        return f"{path}/\n" + "\n".join(lines[:limit])

    try:
        all_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(all_lines)
        chunk = all_lines[offset: offset + limit]
        header = f"[{path}] lines {offset+1}-{offset+len(chunk)} of {total}"
        return header + "\n" + "\n".join(chunk)
    except Exception as e:
        return f"Error reading '{path}': {e}"


@tool
def fs_write(path: str, content: str) -> str:
    """Write content to a file. Same interface as Kiro fs_write (WRITE — requires approval).

    Creates parent directories if needed. Overwrites existing file."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Written {len(content)} chars to '{path}'"
    except Exception as e:
        return f"Error writing '{path}': {e}"


@tool
def execute_bash(command: str, working_dir: str = ".") -> str:
    """Execute a bash command. Same interface as Kiro execute_bash (WRITE — requires approval).

    Output is buffered (not streamed). Interactive commands not supported.
    Use working_dir instead of cd."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            cwd=working_dir,
            timeout=30,
        )
        output = result.stdout + result.stderr
        output = output[:_MAX_OUTPUT_CHARS]
        if result.returncode != 0:
            return f"Exit {result.returncode}:\n{output}"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 30s"
    except Exception as e:
        return f"Error: {e}"


def register_filesystem_tools(registry: ToolRegistry) -> None:
    """Register filesystem tools with correct permissions."""
    registry.register("fs_read", ToolPermission.READ, fs_read)
    registry.register("fs_write", ToolPermission.WRITE, fs_write)
    registry.register("execute_bash", ToolPermission.WRITE, execute_bash)
