"""CLI argument parsing and command handling."""

import sys
from dataclasses import dataclass
from typing import Optional


@dataclass
class CLIArgs:
    """Parsed CLI arguments."""
    config_path: str = "config.toml"
    chat_message: Optional[str] = None
    thread_id: Optional[str] = None
    use_case: Optional[str] = None
    dspy_command: Optional[str] = None  # "evaluate" | "optimize"
    dspy_args: dict = None
    agent_role: Optional[str] = None  # Run as specific agent role instead of orchestrator
    stream_tokens: bool = False
    debug: bool = False
    help: bool = False

    def __post_init__(self):
        if self.dspy_args is None:
            self.dspy_args = {}


def parse_args() -> CLIArgs:
    """Parse command line arguments."""
    args = sys.argv[1:]
    cli_args = CLIArgs()
    
    if "--help" in args or "-h" in args:
        cli_args.help = True
        return cli_args
    
    # dspy subcommand: agent dspy evaluate --module X --dataset Y
    if args and args[0] == "dspy" and len(args) > 1:
        cli_args.dspy_command = args[1]
        dspy_args = {}
        i = 2
        while i < len(args):
            if args[i] == "--config" and i + 1 < len(args):
                cli_args.config_path = args[i + 1]
                i += 2
            elif args[i].startswith("--") and i + 1 < len(args):
                key = args[i][2:].replace("-", "_")
                dspy_args[key] = args[i + 1]
                i += 2
            else:
                i += 1
        cli_args.dspy_args = dspy_args
        return cli_args
    
    if "--use-case" in args:
        idx = args.index("--use-case")
        if idx + 1 < len(args):
            cli_args.use_case = args[idx + 1]
        return cli_args
    
    if "--config" in args:
        idx = args.index("--config")
        if idx + 1 < len(args):
            cli_args.config_path = args[idx + 1]
    
    if "--chat" in args:
        idx = args.index("--chat")
        if idx + 1 < len(args):
            cli_args.chat_message = args[idx + 1]
    
    if "--thread-id" in args:
        idx = args.index("--thread-id")
        if idx + 1 < len(args):
            cli_args.thread_id = args[idx + 1]
    
    if "--role" in args:
        idx = args.index("--role")
        if idx + 1 < len(args):
            cli_args.agent_role = args[idx + 1]
    
    cli_args.stream_tokens = "--stream" in args
    cli_args.debug = "--debug" in args
    
    return cli_args


def clean_argv_for_pydantic():
    """Remove custom flags from sys.argv for pydantic-settings compatibility."""
    custom_flags = {"--chat": 1, "--thread-id": 1, "--role": 1, "--stream": 0, "--debug": 0, "--config": 1}
    clean_argv = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg in custom_flags:
            i += 1 + custom_flags[arg]  # skip flag + its value (if any)
        else:
            clean_argv.append(arg)
            i += 1
    sys.argv = clean_argv


def print_help():
    """Print CLI help message."""
    from agent import __version__
    print(f"""
AI Agent LangGraph v{__version__}

Usage:
  uv run agent [OPTIONS]
  uv run agent --use-case <name>
  uv run agent --role <agent_name>

Options:
  --help                Show this help message
  --config PATH        Path to config.toml (default: ./config.toml)
  --chat "MESSAGE"     Send a single message and get response (non-interactive)
  --role AGENT         Run as specific agent role (researcher, diagnostics, executor, reporter)
  --debug              Show all agent activities (memory, LLM calls, tools, routing)
  --llm-provider NAME  LLM provider: openai, anthropic, ollama (default: config.toml)
  --llm-model NAME     Model name (default: config.toml)
  --use-case NAME      Run a LangGraph use case (01..15)
  --thread-id ID       Resume conversation with given thread ID
  --stream             Enable token-level streaming (default: node-level)

Agent Roles:
  researcher           Research data platform issues and documentation
  diagnostics          Diagnose issues by reading logs and system status
  executor             Execute fixes and modifications (with approval)  
  reporter             Generate reports and summaries of resolutions

Environment:
  OPENAI_API_KEY       Required for OpenAI provider
  ANTHROPIC_API_KEY    Required for Anthropic provider
  AGENT_LLM__PROVIDER  Override LLM provider via env
  AGENT_LLM__MODEL     Override model via env

Examples:
  uv run agent                          Start interactive orchestrator session
  uv run agent --role researcher        Run as research specialist only
  uv run agent --role diagnostics --chat "Check DAG status for user_pipeline"
  uv run agent --chat "Why did my DAG fail?"   Single query with orchestrator
  uv run agent --llm-provider=openai    Start with OpenAI
  uv run agent --thread-id abc123       Resume a conversation
  uv run agent --use-case 03_tool_calling
""")


def run_use_case(name: str) -> None:
    """Run a specific LangGraph use case by name."""
    import importlib
    import inspect

    module = importlib.import_module(f"use_cases.uc_{name}")
    for attr_name in dir(module):
        if attr_name.startswith("build_"):
            build_fn = getattr(module, attr_name)
            if callable(build_fn) and not inspect.signature(build_fn).parameters:
                graph = build_fn()
                print(f"[use-case:{name}] {attr_name}() compiled OK")
                return
    print(f"[use-case:{name}] no zero-arg build_* function found")