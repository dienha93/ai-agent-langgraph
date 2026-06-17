"""User interface components for status display and console formatting."""

import threading
import itertools
import time
from typing import Dict, Optional


class StatusSpinner:
    """Animated spinner for status display."""
    
    def __init__(self):
        self._stop_event = threading.Event()
        self._spinner_text = {"msg": ""}
        self._thread: Optional[threading.Thread] = None
    
    def start(self, message: str):
        """Start the spinner with a message."""
        self._stop_event.clear()
        self._spinner_text["msg"] = message
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
    
    def stop(self):
        """Stop the spinner."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=0.5)
            self._thread = None
        print("\033[2K\r", end="", flush=True)  # Clear line
    
    def _spin(self):
        """Internal spinning animation."""
        for frame in itertools.cycle("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"):
            if self._stop_event.is_set():
                break
            print(f"\033[2K\r\033[90m  {frame} {self._spinner_text['msg']}\033[0m", end="", flush=True)
            time.sleep(0.08)


class ConsoleFormatter:
    """Console text formatting utilities."""
    
    @staticmethod
    def success(message: str) -> str:
        """Format success message in green."""
        return f"\033[32m{message}\033[0m"
    
    @staticmethod
    def error(message: str) -> str:
        """Format error message in red."""
        return f"\033[31m{message}\033[0m"
    
    @staticmethod
    def info(message: str) -> str:
        """Format info message in blue."""
        return f"\033[34m{message}\033[0m"
    
    @staticmethod
    def warning(message: str) -> str:
        """Format warning message in yellow."""
        return f"\033[33m{message}\033[0m"
    
    @staticmethod
    def muted(message: str) -> str:
        """Format muted message in gray."""
        return f"\033[90m{message}\033[0m"
    
    @staticmethod
    def bold(message: str) -> str:
        """Format bold message."""
        return f"\033[1m{message}\033[0m"


class NodeProgressDisplay:
    """Displays progress for graph node execution."""
    
    def __init__(self):
        self.node_labels = {
            "plan_cache": "🔍 Searching memory",
            "supervisor": "🤖 Delegating to agents", 
            "verify": "✅ Verifying fix",
            "replan": "🔄 Replanning",
            "save_plan": "💾 Saving plan",
        }
        self.spinner = StatusSpinner()
    
    def start_thinking(self):
        """Start the thinking spinner."""
        self.spinner.start("Thinking...")
    
    def show_node_progress(self, node_name: str):
        """Show progress for a specific node."""
        label = self.node_labels.get(node_name, "")
        if label:
            self.spinner.stop()
            print(f"\033[90m  ✓ {label}\033[0m")
            self.spinner.start("Working...")
    
    def stop(self):
        """Stop all progress display."""
        self.spinner.stop()


class SessionBanner:
    """Displays session startup banner."""
    
    @staticmethod
    def display(settings, thread_id: str, agents_config: dict, all_tools: list, mcp_names: list):
        """Display interactive session banner."""
        import pyfiglet
        
        tools_str = ", ".join(all_tools[:8]) + ("..." if len(all_tools) > 8 else "")
        mcp_str = ", ".join(mcp_names) if mcp_names else "(none)"
        agents_str = ", ".join(agents_config.keys())
        
        # Generate dynamic banner
        art = pyfiglet.figlet_format(settings.app.name, font="slant")
        art_lines = art.rstrip().split("\n")
        width = max(len(line) for line in art_lines)
        bar = "━" * max(width + 4, 60)

        print(f"\n\033[91m{bar}\033[0m")
        for line in art_lines:
            print(f"\033[91m  {line}\033[0m")
        print(f"\033[91m{'':>4}{settings.app.description}\033[0m")
        print(f"\033[91m{bar}\033[0m")
        print(f"""\033[90m  Config:    {settings.app.agents_config}
  Model:     {settings.llm.provider}/{settings.llm.model}
  Thread:    {thread_id}
  Agents:    {agents_str}
  Tools:     {tools_str}
  MCP:       {mcp_str}
  Commands:  exit | quit | Ctrl+C\033[0m
""")