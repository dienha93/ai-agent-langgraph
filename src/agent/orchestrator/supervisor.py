"""Supervisor prompt building and configuration."""

from typing import Dict, List
from agent.config import AgentConfig


class SupervisorPromptBuilder:
    """Builds dynamic supervisor prompts from agent configurations."""
    
    def __init__(self, description: str = ""):
        self.description = description
    
    def build_prompt(self, agents_config: Dict[str, AgentConfig]) -> str:
        """Build supervisor system prompt dynamically from configured agents."""
        lines = self._build_header()
        lines.extend(self._build_agent_list(agents_config))
        lines.extend(self._build_rules())
        return "\n".join(lines)
    
    def _build_header(self) -> List[str]:
        """Build the prompt header with description."""
        header = f"You are an AI orchestrator.{(' ' + self.description) if self.description else ''}"
        return [
            header,
            "Your job: understand the user's request and delegate to the right specialist agent.",
            "",
            "Available agents:",
        ]
    
    def _build_agent_list(self, agents_config: Dict[str, AgentConfig]) -> List[str]:
        """Build the list of available agents and their descriptions."""
        agent_lines = []
        for name, cfg in agents_config.items():
            agent_lines.append(f"- transfer_to_{name}: {cfg.description}")
        return agent_lines
    
    def _build_rules(self) -> List[str]:
        """Build the orchestration rules."""
        return [
            "",
            "Rules:",
            "- If the request matches an agent's expertise, delegate to that agent.",
            "- If the request is a simple greeting or outside all agents' expertise, respond directly.",
            "- When multiple tasks are independent, call multiple transfer_to_X in a SINGLE response (parallel execution).",
            "- When tasks depend on each other, call them sequentially.",
            "- After receiving agent results, synthesize a clear final response for the user.",
        ]


def get_app_description() -> str:
    """Get app description from config for the supervisor prompt."""
    try:
        from agent.config import Settings
        return Settings(_env_file=None, _cli_parse_args=False).app.description
    except Exception:
        return ""


def build_supervisor_prompt(agents_config: Dict[str, AgentConfig], description: str = "") -> str:
    """Build supervisor system prompt dynamically from configured agents.
    
    Completely generic — no hardcoded domain. The orchestrator's behavior
    is entirely determined by which agents are configured and their descriptions.
    """
    builder = SupervisorPromptBuilder(description)
    return builder.build_prompt(agents_config)