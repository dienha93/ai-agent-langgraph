"""Abstract interfaces for all pluggable components.

Each interface defines the contract. Implementations live in their own modules.
The component registry reads config.toml to select which implementation to use.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TextIO


# --- LLM Interface ---

class LLMProvider(ABC):
    """Abstract LLM provider. Returns a LangChain-compatible BaseChatModel."""

    @abstractmethod
    def create(self, model: str, **kwargs) -> Any:
        """Create and return a configured chat model instance."""
        ...


# --- Memory Interface ---

class MemoryProvider(ABC):
    """Abstract memory backend for knowledge, incidents, plans, and findings."""

    @abstractmethod
    def add(self, content: str, **kwargs) -> None:
        """Store content with metadata."""
        ...

    @abstractmethod
    def search(self, query: str, top_k: int = 5, **kwargs) -> list[dict]:
        """Search stored content. Returns list of {memory, score, metadata}."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Release resources."""
        ...


# --- Checkpointer Interface ---

class CheckpointerProvider(ABC):
    """Abstract checkpointer for LangGraph state persistence."""

    @abstractmethod
    def create(self) -> Any:
        """Create and return a LangGraph-compatible checkpointer."""
        ...


# --- Search Interface ---

class SearchProvider(ABC):
    """Abstract web search provider."""

    @abstractmethod
    def search(self, query: str, max_results: int = 3) -> str:
        """Search the web and return formatted results."""
        ...

    @abstractmethod
    def as_tool(self) -> Any:
        """Return a LangChain @tool wrapping this provider."""
        ...


# --- Logging Interface ---

class LoggingProvider(ABC):
    """Abstract logging backend."""

    @abstractmethod
    def setup(self, level: str = "info", format: str = "console", output: TextIO | None = None) -> None:
        """Configure the logging system."""
        ...

    @abstractmethod
    def get_logger(self, name: str, **context) -> Any:
        """Return a bound logger instance."""
        ...
