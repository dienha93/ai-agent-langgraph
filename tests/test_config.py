"""Tests for agent.config — validates Task 2: Configuration System.

Tests read expected values from config.test.toml via the test_config fixture.
"""

import os
from unittest.mock import patch

import pytest


class TestSettingsDefaults:
    """Settings should load defaults matching config.test.toml."""

    def test_default_llm_provider(self, test_config):
        """Input: Settings() with no overrides
        Expected: llm.provider matches config.test.toml [llm] provider
        Why: Defaults must match the documented test config."""
        from agent.config import Settings

        settings = Settings(_env_file=None, _cli_parse_args=False)
        assert settings.llm.provider == test_config["llm"]["provider"]

    def test_default_llm_model(self, test_config):
        """Input: Settings() with no overrides
        Expected: llm.model matches config.test.toml [llm] model
        Why: Default model must match documented test config."""
        from agent.config import Settings

        settings = Settings(_env_file=None, _cli_parse_args=False)
        assert settings.llm.model == test_config["llm"]["model"]

    def test_default_log_level(self, test_config):
        """Input: Settings() with no overrides
        Expected: logging.level matches config.test.toml [logging] level
        Why: Default log level must match documented test config."""
        from agent.config import Settings

        settings = Settings(_env_file=None, _cli_parse_args=False)
        assert settings.logging.level == test_config["logging"]["level"]

    def test_default_log_format(self, test_config):
        """Input: Settings() with no overrides
        Expected: logging.format matches config.test.toml [logging] format
        Why: Default log format must match documented test config."""
        from agent.config import Settings

        settings = Settings(_env_file=None, _cli_parse_args=False)
        assert settings.logging.format == test_config["logging"]["format"]


class TestEnvOverride:
    """Env vars with AGENT_ prefix should override defaults."""

    def test_env_overrides_provider(self):
        """Input: AGENT_LLM__PROVIDER=anthropic
        Expected: llm.provider == "anthropic"
        Why: Env vars (3rd priority) override defaults (4th priority)."""
        from agent.config import Settings

        with patch.dict(os.environ, {"AGENT_LLM__PROVIDER": "anthropic"}):
            settings = Settings(_env_file=None, _cli_parse_args=False)
            assert settings.llm.provider == "anthropic"

    def test_env_overrides_log_level(self):
        """Input: AGENT_LOGGING__LEVEL=debug
        Expected: logging.level == "debug"
        Why: Env vars override defaults for nested config."""
        from agent.config import Settings

        with patch.dict(os.environ, {"AGENT_LOGGING__LEVEL": "debug"}):
            settings = Settings(_env_file=None, _cli_parse_args=False)
            assert settings.logging.level == "debug"


class TestTomlOverride:
    """config.toml values should override defaults but not env vars."""

    def test_loads_from_toml(self, tmp_path):
        """Input: TOML with provider=anthropic, model=claude-sonnet
        Expected: settings reflect TOML values
        Why: TOML (4th priority) overrides defaults (5th priority)."""
        from agent.config import LLMConfig, LoggingConfig, MemoryConfig, AppConfig
        from pydantic_settings import BaseSettings, SettingsConfigDict, PydanticBaseSettingsSource
        from pydantic_settings.sources import TomlConfigSettingsSource

        toml_file = tmp_path / "config.toml"
        toml_file.write_text('[llm]\nprovider = "anthropic"\nmodel = "claude-sonnet"\n')

        class TestSettings(BaseSettings):
            model_config = SettingsConfigDict(
                env_prefix="AGENT_", env_nested_delimiter="__",
                toml_file=str(toml_file),
            )
            llm: LLMConfig = LLMConfig()
            logging: LoggingConfig = LoggingConfig()
            memory: MemoryConfig = MemoryConfig()
            app: AppConfig = AppConfig()

            @classmethod
            def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings, **kwargs):
                return (init_settings, env_settings, TomlConfigSettingsSource(settings_cls))

        settings = TestSettings(_env_file=None, _cli_parse_args=False)
        assert settings.llm.provider == "anthropic"
        assert settings.llm.model == "claude-sonnet"

    def test_env_overrides_toml(self, tmp_path):
        """Input: TOML provider=anthropic + env AGENT_LLM__PROVIDER=ollama
        Expected: provider == "ollama" (env wins over TOML)
        Why: Env (3rd) beats TOML (4th)."""
        from agent.config import LLMConfig, LoggingConfig, MemoryConfig, AppConfig
        from pydantic_settings import BaseSettings, SettingsConfigDict, PydanticBaseSettingsSource
        from pydantic_settings.sources import TomlConfigSettingsSource

        toml_file = tmp_path / "config.toml"
        toml_file.write_text('[llm]\nprovider = "anthropic"\n')

        class TestSettings(BaseSettings):
            model_config = SettingsConfigDict(
                env_prefix="AGENT_", env_nested_delimiter="__",
                toml_file=str(toml_file),
            )
            llm: LLMConfig = LLMConfig()
            logging: LoggingConfig = LoggingConfig()
            memory: MemoryConfig = MemoryConfig()
            app: AppConfig = AppConfig()

            @classmethod
            def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings, **kwargs):
                return (init_settings, env_settings, TomlConfigSettingsSource(settings_cls))

        with patch.dict(os.environ, {"AGENT_LLM__PROVIDER": "ollama"}):
            settings = TestSettings(_env_file=None, _cli_parse_args=False)
            assert settings.llm.provider == "ollama"


class TestAgentConfig:
    """AgentConfig should parse agents.toml correctly."""

    def test_parses_agent_config(self):
        """Input: AgentConfig with all A2A fields
        Expected: object created with correct values
        Why: Validates Pydantic model accepts all required fields."""
        from agent.config import AgentConfig

        config = AgentConfig(
            name="Test Agent", version="1.0.0", description="A test agent",
            system_prompt="You are a test agent.", tools=["tool_a", "tool_b"],
            mcp_servers=[], permission_level="read_only", memory_agent_id="test",
            tags=["test"], input_modes=["text/plain"], output_modes=["text/plain"],
        )
        assert config.name == "Test Agent"
        assert config.tools == ["tool_a", "tool_b"]
        assert config.permission_level == "read_only"

    def test_loads_agents_from_toml(self, test_config):
        """Input: load_agents_config("agents.toml")
        Expected: dict with 4 agents matching agents_config path from test_config
        Why: Reads real agents.toml and parses each [agents.X] section."""
        from agent.config import load_agents_config

        agents = load_agents_config(test_config["app"]["agents_config"])
        assert "researcher" in agents
        assert "diagnostics" in agents
        assert "executor" in agents
        assert "reporter" in agents
        assert agents["researcher"].permission_level == "read_only"
        assert agents["executor"].permission_level == "write"

    def test_agent_has_a2a_fields(self, test_config):
        """Input: load_agents_config("agents.toml")
        Expected: each agent has A2A-compatible fields
        Why: A2A Agent Card compatibility requires name, version, description, tags, modes."""
        from agent.config import load_agents_config

        agents = load_agents_config(test_config["app"]["agents_config"])
        researcher = agents["researcher"]
        assert researcher.name
        assert researcher.version
        assert researcher.description
        assert researcher.tags
        assert researcher.input_modes
        assert researcher.output_modes


class TestValidation:
    """Invalid config should raise clear errors."""

    def test_invalid_permission_level(self):
        """Input: permission_level="invalid_level"
        Expected: ValidationError raised
        Why: Literal["read_only", "write"] rejects other values."""
        from agent.config import AgentConfig

        with pytest.raises(Exception):
            AgentConfig(
                name="X", version="1.0.0", description="X", system_prompt="X",
                tools=[], mcp_servers=[], permission_level="invalid_level",
                memory_agent_id="x", tags=[], input_modes=["text/plain"],
                output_modes=["text/plain"],
            )
