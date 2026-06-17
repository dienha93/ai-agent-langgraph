"""Tests for agent.llm — validates Task 4: LLM Provider Factory.

Tests read expected provider/model from config.test.toml via test_config fixture.
"""

import pytest


class TestLLMFactory:
    """LLMFactory should return correct model types."""

    def test_openai_provider(self):
        """Input: LLMFactory.create("openai", "gpt-4o", api_key="sk-test")
        Expected: isinstance(model, ChatOpenAI)
        Why: Factory maps "openai" → ChatOpenAI. Dummy key avoids credential validation."""
        from agent.llm import LLMFactory
        from langchain_openai import ChatOpenAI

        model = LLMFactory.create(provider="openai", model="gpt-4o", api_key="sk-test")
        assert isinstance(model, ChatOpenAI)

    def test_anthropic_provider(self):
        """Input: LLMFactory.create("anthropic", "claude-sonnet-4-20250514", api_key="sk-ant-test")
        Expected: isinstance(model, ChatAnthropic)
        Why: Factory maps "anthropic" → ChatAnthropic."""
        from agent.llm import LLMFactory
        from langchain_anthropic import ChatAnthropic

        model = LLMFactory.create(provider="anthropic", model="claude-sonnet-4-20250514", api_key="sk-ant-test")
        assert isinstance(model, ChatAnthropic)

    def test_ollama_provider(self):
        """Input: LLMFactory.create("ollama", "llama3")
        Expected: isinstance(model, ChatOllama)
        Why: Factory maps "ollama" → ChatOllama from langchain_ollama (not deprecated langchain_community)."""
        from agent.llm import LLMFactory
        from langchain_ollama import ChatOllama

        model = LLMFactory.create(provider="ollama", model="llama3")
        assert isinstance(model, ChatOllama)

    def test_default_provider_from_config(self, test_config, api_key):
        """Input: LLMFactory.create using provider/model/endpoint from config.test.toml
        Expected: model is an instance of the correct class for that provider
        Why: Validates factory works with the real configured provider and endpoint.
        Uses real API key from .env if available, falls back to dummy key."""
        from agent.llm import LLMFactory
        from langchain_openai import ChatOpenAI
        from langchain_anthropic import ChatAnthropic
        from langchain_ollama import ChatOllama

        provider = test_config["llm"]["provider"]
        model_name = test_config["llm"]["model"]
        base_url = test_config.get("llm", {}).get("providers", {}).get(provider, {}).get("base_url")

        provider_map = {"openai": ChatOpenAI, "anthropic": ChatAnthropic, "ollama": ChatOllama}

        kwargs = {}
        if provider in ("openai", "anthropic"):
            real_key = api_key[provider]
            kwargs["api_key"] = real_key if real_key else "sk-test"
        if base_url and provider != "ollama":
            kwargs["base_url"] = base_url

        model = LLMFactory.create(provider=provider, model=model_name, **kwargs)
        assert isinstance(model, provider_map[provider])

    def test_unknown_provider_raises(self):
        """Input: LLMFactory.create("unknown", "x")
        Expected: ValueError raised
        Why: Unsupported provider must fail fast with a clear error."""
        from agent.llm import LLMFactory

        with pytest.raises(ValueError, match="Unsupported"):
            LLMFactory.create(provider="unknown", model="x")

    def test_error_lists_supported_providers(self):
        """Input: LLMFactory.create("bad", "x")
        Expected: error message contains "openai", "anthropic", "ollama"
        Why: Developer needs to know valid options without reading source code."""
        from agent.llm import LLMFactory

        with pytest.raises(ValueError) as exc_info:
            LLMFactory.create(provider="bad", model="x")
        msg = str(exc_info.value)
        assert "openai" in msg
        assert "anthropic" in msg
        assert "ollama" in msg
