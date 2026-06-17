"""Base tool class and registry."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class ToolPermission(Enum):
    READ = "read"
    WRITE = "write"


@dataclass
class _ToolEntry:
    name: str
    permission: ToolPermission
    func: Callable


class ToolRegistry:
    """Central registry for all tools with permission metadata."""

    def __init__(self) -> None:
        self._tools: dict[str, _ToolEntry] = {}

    def register(self, name: str, permission: ToolPermission, func: Callable) -> None:
        self._tools[name] = _ToolEntry(name=name, permission=permission, func=func)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get_by_names(self, names: list[str]) -> list[Callable]:
        result = []
        for name in names:
            if name not in self._tools:
                raise KeyError(f"Tool '{name}' not registered")
            result.append(self._tools[name].func)
        return result

    def filter_by_permission(self, permission: ToolPermission) -> list[Callable]:
        return [e.func for e in self._tools.values() if e.permission == permission]

    def get_permission(self, name: str) -> ToolPermission:
        return self._tools[name].permission
