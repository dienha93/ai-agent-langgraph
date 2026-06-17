"""Multi-provider LLM factory using interface pattern.

Each provider implements LLMProvider ABC. The registry selects
the correct implementation based on config.toml [components.llm].provider.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from agent.core.interfaces import LLMProvider


class OpenAILLM(LLMProvider):
    def create(self, model: str, **kwargs) -> BaseChatModel:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, **kwargs)


class AnthropicLLM(LLMProvider):
    def create(self, model: str, **kwargs) -> BaseChatModel:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, **kwargs)


class OllamaLLM(LLMProvider):
    def create(self, model: str, **kwargs) -> BaseChatModel:
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, **kwargs)


class BedrockLLM(LLMProvider):
    def create(self, model: str, **kwargs) -> BaseChatModel:
        from langchain_aws import ChatBedrock
        return ChatBedrock(model_id=model, **kwargs)


# Registry of available implementations
LLM_PROVIDERS: dict[str, type[LLMProvider]] = {
    "openai": OpenAILLM,
    "anthropic": AnthropicLLM,
    "ollama": OllamaLLM,
    "bedrock": BedrockLLM,
}


class LLMFactory:
    """Creates a configured chat model via the provider registry."""

    @staticmethod
    def create(provider: str, model: str, **kwargs) -> BaseChatModel:
        provider_cls = LLM_PROVIDERS.get(provider)
        if not provider_cls:
            supported = ", ".join(LLM_PROVIDERS.keys())
            raise ValueError(f"Unsupported LLM provider '{provider}'. Supported: {supported}")
        return provider_cls().create(model, **kwargs)
