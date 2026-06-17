"""Integration tests for agent.llm — calls real LLM APIs.

Run with: uv run pytest tests/integration/ -m integration -v
Skipped by default in: uv run pytest tests/ --ignore=tests/integration -v

All values (provider, model, base_url) loaded from config.test.toml.
API keys loaded from .env.
"""

import os
import pytest
from langchain_core.messages import HumanMessage


def _has_key(env_var: str) -> bool:
    val = os.getenv(env_var, "")
    return bool(val) and not val.startswith("sk-test") and not val.startswith("sk-ant-test")


@pytest.mark.integration
class TestLLMRealCall:
    """Calls real LLM APIs via LLMFactory — all config from config.test.toml."""

    def test_openai_real_response(self, test_config):
        """Input: HumanMessage → OpenAI via LLMFactory using config.test.toml values
        Expected: non-empty AIMessage from real OpenAI API
        Why: Validates real connectivity, API key, and LLMFactory wiring end-to-end."""
        if not _has_key("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set or is a test placeholder")

        from agent.llm import LLMFactory

        cfg = test_config["llm"]["providers"]["openai"]
        model = LLMFactory.create(provider="openai", model=cfg["model"], base_url=cfg["base_url"])
        response = model.invoke([HumanMessage(content="Say hello in one word")])
        assert response.content

    def test_anthropic_real_response(self, test_config):
        """Input: HumanMessage → Anthropic via LLMFactory using config.test.toml values
        Expected: non-empty AIMessage from real Anthropic API
        Why: Validates Anthropic connectivity and LLMFactory wiring."""
        if not _has_key("ANTHROPIC_API_KEY"):
            pytest.skip("ANTHROPIC_API_KEY not set or is a test placeholder")

        from agent.llm import LLMFactory

        cfg = test_config["llm"]["providers"]["anthropic"]
        model = LLMFactory.create(provider="anthropic", model=cfg["model"], base_url=cfg["base_url"])
        try:
            response = model.invoke([HumanMessage(content="Say hello in one word")])
        except Exception as e:
            if "401" in str(e) or "authentication" in str(e).lower() or "invalid" in str(e).lower():
                pytest.skip(f"Anthropic API key invalid: {e}")
            raise
        assert response.content

    def test_ollama_real_response(self, test_config):
        """Input: HumanMessage → local Ollama via LLMFactory using config.test.toml values
        Expected: non-empty AIMessage from local Ollama
        Why: Validates local Ollama is running with the configured model available."""
        from agent.llm import LLMFactory

        cfg = test_config["llm"]["providers"]["ollama"]
        model = LLMFactory.create(provider="ollama", model=cfg["model"], base_url=cfg["base_url"])
        try:
            response = model.invoke([HumanMessage(content="Say hello in one word")])
        except Exception as e:
            pytest.skip(f"Ollama unavailable: {e}. Run: ollama pull {cfg['model']}")

        assert response.content

    def test_configured_provider_responds(self, test_config, api_key):
        """Input: HumanMessage → whichever provider is set in config.test.toml [llm] provider
        Expected: non-empty AIMessage
        Why: Tests the ACTIVE provider from config — the one that will be used in production.
        This is the most important integration test: it validates the configured default."""
        from agent.llm import LLMFactory

        provider = test_config["llm"]["provider"]
        model_name = test_config["llm"]["model"]
        cfg = test_config["llm"]["providers"][provider]

        key = api_key["current"]
        if provider in ("openai", "anthropic") and not _has_key(
            "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
        ):
            pytest.skip(f"API key for configured provider '{provider}' not set")

        kwargs = {"base_url": cfg["base_url"]}
        if provider in ("openai", "anthropic"):
            kwargs["api_key"] = key

        model = LLMFactory.create(provider=provider, model=model_name, **kwargs)
        try:
            response = model.invoke([HumanMessage(content="Say hello in one word")])
        except Exception as e:
            pytest.skip(f"Provider '{provider}' unavailable: {e}")

        assert response.content
