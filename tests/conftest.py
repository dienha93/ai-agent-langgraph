"""Shared test fixtures.

Loads:
- .env for API keys and secrets (never committed)
- config.test.toml for test settings (provider, model, endpoints)

Tests use the test_config fixture to validate output against configured values.
"""

import os
import tomllib
from pathlib import Path

import pytest
from dotenv import load_dotenv

# Load .env at import time so API keys are available for all tests
load_dotenv(override=False)  # Don't override already-set env vars


@pytest.fixture(scope="session")
def test_config() -> dict:
    """Load config.test.toml — tests validate output against these values.

    Structure:
        test_config["llm"]["provider"]              → e.g. "openai"
        test_config["llm"]["model"]                 → e.g. "gpt-4o-mini"
        test_config["llm"]["providers"]["openai"]   → {"base_url": ...}
        test_config["logging"]["level"]             → e.g. "info"
        test_config["logging"]["format"]            → e.g. "console"
        test_config["memory"]["knowledge_dir"]      → e.g. "knowledge"
        test_config["app"]["agents_config"]         → e.g. "agents.toml"
        test_config["tools"]["airflow"]["base_url"] → e.g. "http://localhost:8080"
    """
    path = Path("config.test.toml")
    with open(path, "rb") as f:
        return tomllib.load(f)


@pytest.fixture(scope="session")
def api_key(test_config) -> dict:
    """Return API keys from environment for the configured providers.

    Keys are loaded from .env — never from config.test.toml.
    Returns empty string if key not set (allows tests to skip gracefully).
    """
    provider = test_config["llm"]["provider"]
    key_map = {
        "openai": os.getenv("OPENAI_API_KEY", ""),
        "anthropic": os.getenv("ANTHROPIC_API_KEY", ""),
        "ollama": "",  # No key needed
    }
    return {
        "current": key_map.get(provider, ""),
        "openai": key_map["openai"],
        "anthropic": key_map["anthropic"],
    }
