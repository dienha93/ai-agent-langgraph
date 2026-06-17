# Product Overview

**AI Agent LangGraph** is a multi-agent troubleshooting system for data platform issues (Apache Airflow, AWS Glue, Databricks).

## Purpose

Automate diagnosis and remediation of data pipeline failures through specialized AI agents that research, diagnose, execute fixes, and document resolutions.

## Core Capabilities

- **Multi-Agent Architecture**: Specialized agents (researcher, diagnostics, executor, reporter) collaborate via supervisor orchestration
- **Long-Term Memory**: Caches successful resolutions using mem0ai for faster future troubleshooting
- **Verification & Replan**: Automatically verifies fixes worked; retries with different strategies on failure
- **Permission System**: Read-only tools execute immediately; write operations require human approval with session-level trust
- **Skills System**: Auto-discovers domain-specific troubleshooting runbooks from `skills/` directory
- **MCP Integration**: Extensible via Model Context Protocol servers for additional tools

## Target Platforms

- Apache Airflow (DAG failures, task issues)
- AWS Glue (job failures, crawler issues)
- Databricks (cluster problems, job failures)

## Interaction Modes

- **Interactive**: Chat-based troubleshooting session with persistent thread history
- **Single Query**: One-shot question/answer mode (`--chat "message"`)
- **Streaming**: Token-level or node-level progress display
