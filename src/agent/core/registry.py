"""Component registry — config-driven dependency injection.

Reads [components] section from config.toml and instantiates
the correct implementation for each interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ComponentsConfig:
    """Configuration for component provider selection."""
    llm: str = "openai"
    memory: str = "mem0"
    checkpointer: str = "sqlite"
    search: str = "duckduckgo"
    logging: str = "structlog"


class ComponentRegistry:
    """Central registry that resolves and caches component instances from config."""

    def __init__(self, config: ComponentsConfig | None = None):
        self._config = config or ComponentsConfig()
        self._cache: dict[str, Any] = {}

    @classmethod
    def from_settings(cls, settings) -> ComponentRegistry:
        """Create registry from application Settings object."""
        components_cfg = ComponentsConfig()
        # Read from [components] section if available
        if hasattr(settings, 'components'):
            c = settings.components
            components_cfg.llm = getattr(c, 'llm', 'openai')
            components_cfg.memory = getattr(c, 'memory', 'mem0')
            components_cfg.checkpointer = getattr(c, 'checkpointer', 'sqlite')
            components_cfg.search = getattr(c, 'search', 'duckduckgo')
            components_cfg.logging = getattr(c, 'logging', 'structlog')
        else:
            # Fallback: derive from existing config sections
            components_cfg.llm = settings.llm.provider
        return cls(components_cfg)

    @property
    def config(self) -> ComponentsConfig:
        return self._config

    def create_llm(self, model: str, **kwargs):
        """Create an LLM instance using the configured provider."""
        from agent.providers.llm import LLMFactory
        return LLMFactory.create(self._config.llm, model, **kwargs)

    def create_memory(self, db_path: str = ".data/mem0"):
        """Create a memory store using the configured provider."""
        from agent.providers.memory import MemoryStore
        return MemoryStore(db_path=db_path, provider=self._config.memory)

    def create_checkpointer(self, **kwargs):
        """Create a checkpointer using the configured provider."""
        from agent.providers.checkpointer import get_checkpointer
        return get_checkpointer(self._config.checkpointer, **kwargs)

    def get_search_provider(self):
        """Get the configured search provider class."""
        from agent.providers.search import SEARCH_PROVIDERS
        cls = SEARCH_PROVIDERS.get(self._config.search)
        if not cls:
            raise ValueError(f"Unsupported search provider '{self._config.search}'")
        return cls()

    def setup_logging(self, level: str = "info", format: str = "console"):
        """Setup logging using the configured provider."""
        from agent.core.logging import setup_logging
        setup_logging(level=level, format=format, provider=self._config.logging)

    def available_providers(self) -> dict[str, list[str]]:
        """List all available providers per component."""
        from agent.providers.llm import LLM_PROVIDERS
        from agent.providers.memory import MEMORY_PROVIDERS
        from agent.providers.checkpointer import CHECKPOINTER_PROVIDERS
        from agent.providers.search import SEARCH_PROVIDERS
        from agent.core.logging import LOGGING_PROVIDERS
        return {
            "llm": list(LLM_PROVIDERS.keys()),
            "memory": list(MEMORY_PROVIDERS.keys()),
            "checkpointer": list(CHECKPOINTER_PROVIDERS.keys()),
            "search": list(SEARCH_PROVIDERS.keys()),
            "logging": list(LOGGING_PROVIDERS.keys()),
        }
