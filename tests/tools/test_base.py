"""Tests for agent.tools.base — validates Task 5: Tool Registry.

These tests verify:
- ToolRegistry registers tools with name and permission
- get_by_names() returns correct subset
- filter_by_permission() works
"""

import pytest


class TestToolRegistry:
    def test_register_and_get(self):
        from agent.tools.base import ToolRegistry, ToolPermission

        registry = ToolRegistry()
        registry.register("search_web", permission=ToolPermission.READ, func=lambda: None)
        registry.register("restart_dag", permission=ToolPermission.WRITE, func=lambda: None)

        assert "search_web" in registry
        assert "restart_dag" in registry

    def test_get_by_names(self):
        from agent.tools.base import ToolRegistry, ToolPermission

        registry = ToolRegistry()
        registry.register("a", permission=ToolPermission.READ, func=lambda: "a")
        registry.register("b", permission=ToolPermission.WRITE, func=lambda: "b")
        registry.register("c", permission=ToolPermission.READ, func=lambda: "c")

        result = registry.get_by_names(["a", "c"])
        assert len(result) == 2

    def test_get_by_names_unknown_raises(self):
        from agent.tools.base import ToolRegistry, ToolPermission

        registry = ToolRegistry()
        registry.register("a", permission=ToolPermission.READ, func=lambda: None)

        with pytest.raises(KeyError):
            registry.get_by_names(["a", "nonexistent"])

    def test_filter_by_permission(self):
        from agent.tools.base import ToolRegistry, ToolPermission

        registry = ToolRegistry()
        registry.register("read1", permission=ToolPermission.READ, func=lambda: None)
        registry.register("write1", permission=ToolPermission.WRITE, func=lambda: None)
        registry.register("read2", permission=ToolPermission.READ, func=lambda: None)

        reads = registry.filter_by_permission(ToolPermission.READ)
        assert len(reads) == 2

        writes = registry.filter_by_permission(ToolPermission.WRITE)
        assert len(writes) == 1

    def test_get_permission(self):
        from agent.tools.base import ToolRegistry, ToolPermission

        registry = ToolRegistry()
        registry.register("my_tool", permission=ToolPermission.WRITE, func=lambda: None)

        assert registry.get_permission("my_tool") == ToolPermission.WRITE
