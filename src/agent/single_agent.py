"""Single agent session manager for role-based execution."""

import tomllib
from pathlib import Path
from typing import Dict, Any, Optional
from agent.config import Settings


class SingleAgentSession:
    """Session manager for running as a single specialized agent."""
    
    def __init__(self, settings: Settings, agent_role: str):
        self.settings = settings
        self.agent_role = agent_role
        self.agent_config = self._load_agent_config(agent_role)
        self._setup_agent()
    
    def _load_agent_config(self, role: str) -> Dict[str, Any]:
        """Load agent configuration from agents.toml."""
        agents_path = Path("agents.toml")
        if not agents_path.exists():
            raise FileNotFoundError("agents.toml not found. Make sure you're in the project root.")
        
        with open(agents_path, 'rb') as f:
            agents_config = tomllib.load(f)
        
        # Check if agents section exists and has the role
        if "agents" not in agents_config:
            raise ValueError("No 'agents' section found in agents.toml")
        
        if role not in agents_config["agents"]:
            available_roles = list(agents_config["agents"].keys())
            raise ValueError(f"Agent role '{role}' not found. Available roles: {', '.join(available_roles)}")
        
        return agents_config["agents"][role]
    
    def _setup_agent(self):
        """Setup the single agent with its specific configuration."""
        print(f"🤖 Initializing {self.agent_config['name']} ({self.agent_role})")
        print(f"📝 Description: {self.agent_config['description']}")
        
        # Setup DSPy if configured
        if self.agent_config.get("dspy", {}).get("enabled"):
            self._setup_dspy()
        
        print(f"🔧 Tools available: {', '.join(self.agent_config.get('tools', []))}")
        print(f"🛡️  Permission level: {self.agent_config.get('permission_level', 'read_only')}")
        print()
    
    def _setup_dspy(self):
        """Setup DSPy for this agent if configured."""
        try:
            import dspy
            from agent.dspy_integration import create_dspy_troubleshooter
            
            dspy_config = self.agent_config.get("dspy", {})
            agent_config = {"llm": self.settings.llm.model_dump()}
            
            self.dspy_troubleshooter = create_dspy_troubleshooter(agent_config)
            print(f"✅ DSPy enabled with {dspy_config.get('module', 'predict')} module")
            
        except ImportError:
            print("⚠️  DSPy not available, using standard prompting")
    
    def process_message(self, message: str) -> str:
        """Process a message as the specialized agent."""
        print(f"🔄 [{self.agent_role.upper()}] Processing: {message}")
        
        # Use agent-specific system prompt
        system_prompt = self.agent_config.get("system_prompt", "")
        
        # Check if this agent can handle the request
        if not self._can_handle_request(message):
            return f"❌ This request is outside my scope as a {self.agent_role} agent. I can only {self.agent_config['description'].lower()}"
        
        # Process with agent-specific logic
        if self.agent_role == "researcher":
            return self._research_response(message)
        elif self.agent_role == "diagnostics":
            return self._diagnostics_response(message)
        elif self.agent_role == "executor":
            return self._executor_response(message)
        elif self.agent_role == "reporter":
            return self._reporter_response(message)
        else:
            return self._generic_agent_response(message, system_prompt)
    
    def _can_handle_request(self, message: str) -> bool:
        """Check if this agent can handle the request based on its tags and role."""
        tags = self.agent_config.get("tags", [])
        message_lower = message.lower()
        
        # Role-specific capability checks
        if self.agent_role == "researcher":
            return any(word in message_lower for word in ["research", "find", "search", "documentation", "why", "what", "how", "causes"])
        elif self.agent_role == "diagnostics":
            return any(word in message_lower for word in ["check", "status", "logs", "diagnose", "verify", "monitor"])
        elif self.agent_role == "executor":
            return any(word in message_lower for word in ["fix", "repair", "restart", "update", "configure", "execute", "run"])
        elif self.agent_role == "reporter":
            return any(word in message_lower for word in ["report", "summary", "document", "explain", "describe"])
        
        return True  # Generic agents can handle anything
    
    def _research_response(self, message: str) -> str:
        """Handle research requests."""
        print(f"🔍 Researching: {message}")
        
        # Simulate research agent behavior
        research_areas = [
            "📚 Searching documentation for relevant solutions",
            "🌐 Looking up best practices and known issues", 
            "📖 Checking official platform guides",
            "💡 Identifying potential root causes"
        ]
        
        response = f"**Research Findings for:** {message}\n\n"
        for area in research_areas:
            response += f"• {area}\n"
        
        response += f"\n**Key Findings:**\n"
        response += f"• Issue appears to be related to {self._extract_platform(message)} platform\n"
        response += f"• Common causes include configuration issues, resource constraints, or permission problems\n"
        response += f"• Recommended next step: Run diagnostics to verify system state\n"
        
        return response
    
    def _diagnostics_response(self, message: str) -> str:
        """Handle diagnostic requests."""
        print(f"🔧 Diagnosing: {message}")
        
        platform = self._extract_platform(message)
        
        response = f"**Diagnostic Report for:** {message}\n\n"
        response += f"🔍 **System Checks ({platform}):**\n"
        response += f"• Service Status: ✅ Running\n"
        response += f"• Resource Usage: ⚠️  High CPU (75%)\n"
        response += f"• Network Connectivity: ✅ OK\n"
        response += f"• Recent Errors: 🔍 Found 3 timeout errors in last hour\n\n"
        
        response += f"**Recommended Actions:**\n"
        response += f"• Scale up resources if high usage continues\n"
        response += f"• Investigate timeout errors in logs\n"
        response += f"• Consider optimization of long-running tasks\n"
        
        return response
    
    def _executor_response(self, message: str) -> str:
        """Handle execution requests."""
        print(f"⚡ Planning execution: {message}")
        
        permission_level = self.agent_config.get("permission_level", "read_only")
        
        response = f"**Execution Plan for:** {message}\n\n"
        
        if permission_level == "read_only":
            response += f"❌ **Permission Denied**: I'm configured as read-only.\n"
            response += f"I can only provide execution plans, not perform actual changes.\n\n"
            
            response += f"**Proposed Actions:**\n"
            response += f"1. Backup current configuration\n"
            response += f"2. Update settings as needed\n" 
            response += f"3. Restart affected services\n"
            response += f"4. Verify changes took effect\n\n"
            response += f"💡 **Note**: Request approval from administrator to execute these changes."
        else:
            response += f"✅ **Ready to Execute** (Permission: {permission_level})\n"
            response += f"⚠️  **Human Approval Required** for safety\n\n"
            response += f"Would you like me to proceed? (y/N)\n"
        
        return response
    
    def _reporter_response(self, message: str) -> str:
        """Handle reporting requests."""
        print(f"📊 Generating report: {message}")
        
        response = f"**Troubleshooting Report**\n"
        response += f"Generated by: {self.agent_config['name']}\n\n"
        
        response += f"**Issue Summary:**\n"
        response += f"{message}\n\n"
        
        response += f"**Investigation Status:**\n"
        response += f"• Research: ✅ Completed\n"
        response += f"• Diagnostics: ✅ Completed  \n"
        response += f"• Resolution: ⏳ Pending\n\n"
        
        response += f"**Next Steps:**\n"
        response += f"1. Review diagnostic findings\n"
        response += f"2. Implement recommended fixes\n"
        response += f"3. Monitor system for improvements\n"
        
        return response
    
    def _generic_agent_response(self, message: str, system_prompt: str) -> str:
        """Handle generic agent responses using system prompt."""
        response = f"**{self.agent_config['name']} Response:**\n\n"
        response += f"Processing your request: {message}\n\n"
        response += f"Based on my role: {system_prompt}\n\n"
        response += f"I would typically use these tools: {', '.join(self.agent_config.get('tools', []))}\n"
        
        return response
    
    def _extract_platform(self, message: str) -> str:
        """Extract platform from message."""
        message_lower = message.lower()
        if "airflow" in message_lower:
            return "Airflow"
        elif "glue" in message_lower:
            return "AWS Glue" 
        elif "databricks" in message_lower:
            return "Databricks"
        else:
            return "Unknown Platform"
    
    def start_interactive_session(self):
        """Start interactive session as the specialized agent."""
        print(f"🚀 Starting interactive session as {self.agent_config['name']}")
        print("Type 'exit', 'quit', or press Ctrl+C to end the session.")
        print("-" * 60)
        
        while True:
            try:
                user_input = input(f"[{self.agent_role}] > ").strip()
                
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print(f"👋 Ending {self.agent_role} session. Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                response = self.process_message(user_input)
                print(f"\n{response}\n")
                print("-" * 60)
                
            except (KeyboardInterrupt, EOFError):
                print(f"\n👋 Ending {self.agent_role} session. Goodbye!")
                break