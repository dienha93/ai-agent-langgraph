"""Tests for Task 1: Project Scaffolding + CLI integration.

Tests read expected values from config.test.toml via the test_config fixture.
"""

import json
import os
import subprocess
import sys


class TestPackageImport:
    """UC 1.1: Package is importable."""

    def test_import_agent(self):
        """Input: import agent
        Expected: no ImportError, __version__ == '0.1.0'
        Why: Confirms pyproject.toml build config is correct and package initializes."""
        import agent
        assert agent.__version__ == "0.1.0"

    def test_all_submodules_importable(self):
        """Input: import each submodule
        Expected: no ImportError for any module
        Why: Confirms all __init__.py files exist and no syntax errors in stubs."""
        from agent import app, config, llm, state, graph, harness, memory, permissions, mcp
        from agent.tools import base, search, filesystem, database, airflow, glue, databricks
        assert True


class TestCLIStartup:
    """UC 1.2: CLI entrypoint starts and logs correctly."""

    def test_cli_starts_and_logs(self, test_config):
        """Input: `uv run agent`
        Expected: stdout contains 'starting', version '0.1.0', and configured provider
        Why: app.py bootstraps config → logging → emits startup log.
        Provider in log must match config.test.toml [llm] provider."""
        result = subprocess.run(
            [sys.executable, "-m", "agent.app"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "starting" in result.stdout
        assert "0.1.0" in result.stdout
        assert test_config["llm"]["provider"] in result.stdout

    def test_cli_json_format_via_env(self, test_config):
        """Input: AGENT_LOGGING__FORMAT=json uv run agent
        Expected: stdout lines are valid JSON, first line has event=starting
        Why: env var overrides default console format → JSON output."""
        result = subprocess.run(
            [sys.executable, "-m", "agent.app"],
            capture_output=True, text=True,
            env={**os.environ, "AGENT_LOGGING__FORMAT": "json"},
        )
        assert result.returncode == 0
        lines = [l for l in result.stdout.strip().splitlines() if l.strip()]
        assert len(lines) >= 1
        first = json.loads(lines[0])
        assert first["event"] == "starting"
        assert first["level"] == test_config["logging"]["level"]
        assert first["agent"] == "app"

    def test_cli_provider_override_via_env(self):
        """Input: AGENT_LLM__PROVIDER=anthropic uv run agent
        Expected: log shows provider=anthropic
        Why: env var overrides default provider — confirms config priority works end-to-end."""
        result = subprocess.run(
            [sys.executable, "-m", "agent.app"],
            capture_output=True, text=True,
            env={**os.environ, "AGENT_LLM__PROVIDER": "anthropic"},
        )
        assert result.returncode == 0
        assert "anthropic" in result.stdout

    def test_cli_mcp_config_loaded_at_startup(self):
        """Input: `uv run agent`
        Expected: stdout contains 'mcp_loaded' log event
        Why: MCP server config must be loaded at startup so agents can use MCP tools.
        The log confirms MCPManager.from_agents_toml() was called with the configured agents_config path."""
        result = subprocess.run(
            [sys.executable, "-m", "agent.app"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "mcp_loaded" in result.stdout


class TestCLIUseCases:
    """UC CLI: All LangGraph use cases compile and run via CLI."""

    USE_CASES = [
        "01_basic_state_graph", "02_conditional_edges", "03_tool_calling",
        "04_persistence", "05_streaming", "06_human_in_the_loop",
        "07_subgraphs", "08_command", "09_send_map_reduce", "10_memory",
        "11_recursion_limit", "12_node_caching", "13_functional_api",
        "14_multi_agent_handoffs", "15_runtime_context",
    ]

    def test_all_use_cases_compile_via_cli(self):
        """Input: `uv run agent --use-case <name>` for each of 15 use cases
        Expected: exit code 0, output contains '[use-case:<name>]'
        Why: Confirms each LangGraph feature compiles and runs in our installed environment."""
        for uc in self.USE_CASES:
            result = subprocess.run(
                [sys.executable, "-m", "agent.app", "--use-case", uc],
                capture_output=True, text=True,
            )
            assert result.returncode == 0, f"UC {uc} failed:\n{result.stdout}\n{result.stderr}"
            assert f"[use-case:{uc}]" in result.stdout, f"UC {uc} missing output"


class TestDependencies:
    """UC 1.3: Core dependencies are installed."""

    def test_langgraph_installed(self):
        import langgraph
        assert langgraph is not None

    def test_langchain_installed(self):
        import langchain
        assert langchain is not None

    def test_pydantic_settings_installed(self):
        import pydantic_settings
        assert pydantic_settings is not None

    def test_structlog_installed(self):
        import structlog
        assert structlog is not None

    def test_mem0_installed(self):
        import mem0
        assert mem0 is not None


class TestProjectStructure:
    """UC 1.4: Project files exist."""

    def test_config_toml_exists(self):
        from pathlib import Path
        assert Path("config.toml").exists()

    def test_agents_toml_exists(self, test_config):
        """Input: check agents_config path from test_config
        Expected: file exists
        Why: agents.toml path is configured in config.test.toml."""
        from pathlib import Path
        assert Path(test_config["app"]["agents_config"]).exists()

    def test_knowledge_dir_exists(self, test_config):
        """Input: check knowledge_dir from test_config
        Expected: directory exists with subdirs for each platform
        Why: knowledge_dir is configured in config.test.toml."""
        from pathlib import Path
        base = Path(test_config["memory"]["knowledge_dir"])
        assert (base / "airflow").is_dir()
        assert (base / "glue").is_dir()
        assert (base / "databricks").is_dir()
