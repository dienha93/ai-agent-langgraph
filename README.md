# AI Agent LangGraph

Data Platform Troubleshooting Multi-Agent System using LangGraph.

## Quick Start

```bash
uv sync
uv run agent
```

## Configuration

Priority: CLI args > config.toml > env vars (AGENT_ prefix) > defaults

```bash
cp .env.example .env
# Edit .env with your API keys
uv run agent --llm-provider=openai
```
