"""Session management and orchestrator setup."""

from typing import Dict, List, Optional, Tuple
from agent.config import Settings, load_agents_config
from agent.runtime.usage import UsageTracker
from agent.runtime.streaming import StreamingManager
from agent.runtime.ui import SessionBanner
from agent.providers.dspy.tracer import ConversationTracer


class SessionManager:
    """Manages agent sessions and orchestrator configuration."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.usage_tracker = UsageTracker(settings.llm.model)
        self.streaming_manager = StreamingManager(self.usage_tracker)
        self.tracer = ConversationTracer()
        self._graph = None
    
    def create_thread_id(self, prefix: str = "session") -> str:
        """Create a new thread ID."""
        import uuid
        return f"{prefix}-{uuid.uuid4().hex[:8]}"
    
    def create_config(self, thread_id: str) -> dict:
        """Create graph configuration."""
        return {"configurable": {"thread_id": thread_id, "recursion_limit": 25}}
    
    def get_orchestrator_graph(self):
        """Get or create the orchestrator graph."""
        if self._graph is None:
            from agent.orchestrator.graph import build_orchestrator
            self._graph = build_orchestrator(self.settings.app.agents_config)
        return self._graph
    
    def gather_session_info(self) -> Tuple[Dict, List[str], List[str], List[str]]:
        """Gather information for session banner display."""
        try:
            agents_config = load_agents_config(self.settings.app.agents_config)
            all_tools = sorted({t for cfg in agents_config.values() for t in cfg.tools})
            agent_names = list(agents_config.keys())
        except Exception:
            all_tools, agent_names, agents_config = [], [], {}
        
        try:
            from agent.extensions.mcp import MCPManager
            mcp = MCPManager.from_agents_toml(self.settings.app.agents_config)
            mcp_names = list(mcp._configs.keys())
        except Exception:
            mcp_names = []
        
        return agents_config, all_tools, agent_names, mcp_names
    
    def display_banner(self, thread_id: str):
        """Display the interactive session banner."""
        agents_config, all_tools, _, mcp_names = self.gather_session_info()
        SessionBanner.display(self.settings, thread_id, agents_config, all_tools, mcp_names)
    
    def process_single_query(self, message: str, thread_id: Optional[str] = None, 
                           stream_tokens: bool = False, debug: bool = False) -> str:
        """Process a single query and return the response."""
        tid = thread_id or self.create_thread_id("chat")
        config = self.create_config(tid)
        graph = self.get_orchestrator_graph()
        
        if stream_tokens:
            return self.streaming_manager.process_single_query_stream(graph, message, config)
        else:
            from agent.runtime.execution import ExecutionManager
            execution_manager = ExecutionManager(self.usage_tracker, tracer=self.tracer)
            return execution_manager.invoke_with_status(
                graph, message, config, debug=debug, model=self.settings.llm.model
            )
    
    def start_interactive_session(self, thread_id: Optional[str] = None, 
                                stream_tokens: bool = False, debug: bool = False):
        """Start an interactive chat session."""
        from langchain_core.messages import HumanMessage
        
        graph = self.get_orchestrator_graph()
        tid = thread_id or self.create_thread_id()
        config = self.create_config(tid)
        
        self.display_banner(tid)
        
        while True:
            try:
                user_input = input("\033[1mYou:\033[0m ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n\n\033[90mGoodbye!\033[0m")
                break
            
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("\033[90mGoodbye!\033[0m")
                break
            
            try:
                if stream_tokens:
                    final_answer, input_tokens, output_tokens = self.streaming_manager.process_interactive_stream(
                        graph, user_input, config
                    )
                    self.usage_tracker.print_usage(input_tokens, output_tokens)
                else:
                    from agent.runtime.execution import ExecutionManager
                    execution_manager = ExecutionManager(self.usage_tracker, tracer=self.tracer)
                    execution_manager.invoke_with_status(
                        graph, user_input, config, debug=debug, 
                        model=self.settings.llm.model
                    )
            except Exception as e:
                print(f"\n\033[31m  ❌ Error: {e}\033[0m\n")


def initialize_application(config_path: str, debug: bool = False) -> Tuple[Settings, int, int]:
    """Initialize the application with configuration and dependencies."""
    from agent.config import Settings
    from agent.core.logging import setup_logging, get_logger
    from agent.extensions.mcp import MCPManager
    from agent.extensions.skills import SkillManager
    from pathlib import Path
    import os
    import asyncio
    
    # Load .env file
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())
    
    # Initialize settings with custom config path
    Settings.model_config["toml_file"] = config_path
    settings = Settings()
    
    # Setup logging (debug flag overrides config level)
    log_level = "debug" if debug else settings.logging.level
    setup_logging(level=log_level, format=settings.logging.format)
    logger = get_logger("app")
    
    # Suppress noisy third-party HTTP loggers
    import logging as _logging
    _logging.getLogger("httpx").setLevel(_logging.WARNING)
    _logging.getLogger("httpcore").setLevel(_logging.WARNING)
    _logging.getLogger("mem0").setLevel(_logging.WARNING)
    
    # Configure DSPy LM (lazy — only if dspy is used by an agent)
    try:
        import dspy
        from agent.providers.dspy.lm_adapter import get_dspy_lm
        dspy.configure(lm=get_dspy_lm(settings))
    except Exception:
        pass  # DSPy not configured — agents without [dspy] block still work
    
    # Discover skills
    skills = SkillManager(settings.skills.path)
    
    # Index knowledge
    knowledge_count = 0
    try:
        from agent.providers.memory import MemoryStore
        memory = MemoryStore(db_path=settings.memory.db_path)
        agents_config = load_agents_config(settings.app.agents_config)
        knowledge_dir = settings.memory.knowledge_dir
        for agent_name, agent_cfg in agents_config.items():
            agent_knowledge_dir = os.path.join(knowledge_dir, agent_name)
            if os.path.isdir(agent_knowledge_dir):
                knowledge_count += memory.index_knowledge(
                    agent_knowledge_dir, agent_id=agent_cfg.memory_agent_id
                )
    except Exception:
        pass
    
    # Probe MCP servers
    mcp = MCPManager.from_agents_toml(settings.app.agents_config)
    if mcp._configs:
        asyncio.run(mcp.probe_servers())
    
    # Log startup event (must be first log for tests/monitoring)
    from agent import __version__
    logger.info("starting",
        version=__version__, config=config_path,
        provider=settings.llm.provider, model=settings.llm.model,
        skills=skills.skill_count, knowledge=knowledge_count,
        mcp=len(mcp._configs),
    )
    
    # Log MCP details
    logger.info("mcp_loaded", servers=len(mcp._configs), config=settings.app.agents_config)
    
    return settings, skills.skill_count, knowledge_count