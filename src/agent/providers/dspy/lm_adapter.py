"""DSPy LM Adapter — bridges platform config to dspy.LM."""

import dspy

from agent.config import Settings

# Map our provider names to litellm provider prefixes
_PROVIDER_PREFIX = {
    "openai": "openai",
    "anthropic": "anthropic",
    "ollama": "ollama_chat",
    "bedrock": "bedrock",
}


def get_dspy_lm(settings: Settings | None = None) -> dspy.LM:
    """Create a dspy.LM from platform Settings.

    Reads provider, model, and options from config.toml [llm] section.
    Maps to litellm format: "provider/model" + kwargs.
    """
    if settings is None:
        settings = Settings(_env_file=None, _cli_parse_args=False)

    provider = settings.llm.provider
    model = settings.llm.model
    options = dict(settings.llm.options)

    # Build litellm model string
    prefix = _PROVIDER_PREFIX.get(provider, provider)
    model_str = f"{prefix}/{model}"

    # Map our base_url to litellm's api_base
    kwargs = {}
    if "base_url" in options:
        kwargs["api_base"] = options.pop("base_url")

    # Forward remaining options (temperature, max_tokens, etc.)
    kwargs.update(options)

    return dspy.LM(model_str, **kwargs)
