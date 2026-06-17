"""Layered configuration: CLI → config.toml → env vars → defaults."""

from __future__ import annotations

from typing import Literal

import tomllib
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict, PydanticBaseSettingsSource
from pydantic_settings.sources import TomlConfigSettingsSource


class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o"
    options: dict = {}  # Any extra kwargs passed directly to the LLM constructor (base_url, temperature, etc.)


class LoggingConfig(BaseModel):
    level: str = "info"
    format: Literal["json", "console"] = "console"


class MemoryConfig(BaseModel):
    knowledge_dir: str = "knowledge"
    db_path: str = ".data/mem0"


class SkillsConfig(BaseModel):
    path: str = "skills"  # Auto-discover all SKILL.md files from this directory


class OrchestratorDspyConfig(BaseModel):
    enabled: bool = False
    module: str = "chain_of_thought"
    signature: str = "user_request, available_agents -> selected_agent, reasoning"
    instruction: str = "Route the user request to the most appropriate specialist agent."


class AppConfig(BaseModel):
    agents_config: str = "agents.toml"
    name: str = "AI AGENT"
    description: str = ""
    dspy: OrchestratorDspyConfig = OrchestratorDspyConfig()


class ComponentsConfig(BaseModel):
    llm: str = "openai"
    memory: str = "mem0"
    checkpointer: str = "sqlite"
    search: str = "duckduckgo"
    logging: str = "structlog"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        toml_file="config.toml",
        cli_parse_args=True,
        extra="ignore",
    )

    llm: LLMConfig = LLMConfig()
    logging: LoggingConfig = LoggingConfig()
    memory: MemoryConfig = MemoryConfig()
    skills: SkillsConfig = SkillsConfig()
    app: AppConfig = AppConfig()
    components: ComponentsConfig = ComponentsConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
        **kwargs,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Priority (highest first): CLI > init > env > TOML > defaults."""
        toml_source = TomlConfigSettingsSource(settings_cls)
        return (init_settings, env_settings, toml_source)


# --- Agent Config (A2A-compatible) ---


class DspyFieldConfig(BaseModel):
    name: str
    description: str = ""
    type: str = "str"


class DspyAgentConfig(BaseModel):
    enabled: bool = True
    module: str = "predict"  # predict | chain_of_thought | react | refine | best_of_n | ensemble
    signature: str = ""  # "input1, input2 -> output1, output2"
    instruction: str = ""
    adapter: str = "chat"  # chat | json | text
    fields: list[DspyFieldConfig] = []

    def model_post_init(self, __context):
        """Validate config on load."""
        valid_modules = ("predict", "chain_of_thought", "react", "refine", "best_of_n", "ensemble")
        if self.module not in valid_modules:
            raise ValueError(f"Invalid dspy module '{self.module}'. Valid: {', '.join(valid_modules)}")
        if self.enabled and not self.signature:
            raise ValueError(f"dspy.signature is required when dspy.enabled=true")
        if self.signature and "->" not in self.signature:
            raise ValueError(f"Invalid dspy.signature '{self.signature}'. Expected 'inputs -> outputs'")


class AgentConfig(BaseModel):
    name: str
    version: str
    description: str
    system_prompt: str
    tools: list[str]
    mcp_servers: list[str]
    permission_level: Literal["read_only", "write"]
    memory_agent_id: str
    tags: list[str]
    input_modes: list[str]
    output_modes: list[str]
    # Optional per-agent LLM override (falls back to global [llm] if not set)
    llm_provider: str = ""
    llm_model: str = ""
    llm_options: dict = {}
    # Optional DSPy configuration
    dspy: DspyAgentConfig | None = None


def load_agents_config(path: str = "agents.toml") -> dict[str, AgentConfig]:
    """Load agent definitions from a TOML file."""
    with open(path, "rb") as f:
        data = tomllib.load(f)

    agents = {}
    for key, value in data.get("agents", {}).items():
        agents[key] = AgentConfig(**value)
    return agents
