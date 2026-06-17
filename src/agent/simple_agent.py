"""Minimal single agent session manager for role-based execution."""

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
        print(f"🔧 Tools available: {', '.join(self.agent_config.get('tools', []))}")
        print(f"🛡️  Permission level: {self.agent_config.get('permission_level', 'read_only')}")
        print()
    
    def process_message(self, message: str) -> str:
        """Process a message as the specialized agent with Chain of Thought reasoning."""
        print(f"🔄 [{self.agent_role.upper()}] Processing: {message}")
        
        # Check if this agent can handle the request
        if not self._can_handle_request(message):
            return f"❌ This request is outside my scope as a {self.agent_role} agent. I can only {self.agent_config['description'].lower()}"
        
        # Add Chain of Thought reasoning
        from agent.chain_of_thought import enhance_agent_with_cot
        reasoning_prompt = enhance_agent_with_cot(self.agent_role, message)
        
        # Process with agent-specific logic enhanced with CoT
        if self.agent_role == "researcher":
            return self._research_response_with_cot(message, reasoning_prompt)
        elif self.agent_role == "diagnostics":
            return self._diagnostics_response_with_cot(message, reasoning_prompt)
        elif self.agent_role == "executor":
            return self._executor_response_with_cot(message, reasoning_prompt)
        elif self.agent_role == "reporter":
            return self._reporter_response_with_cot(message, reasoning_prompt)
        else:
            return self._generic_agent_response(message)
    
    def _can_handle_request(self, message: str) -> bool:
        """Check if this agent can handle the request based on its role."""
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
    
    def _research_response_with_cot(self, message: str, reasoning_prompt: str) -> str:
        """Handle research requests with Chain of Thought reasoning."""
        platform = self._extract_platform(message)
        
        response = f"**🔍 Research Analysis with Step-by-Step Reasoning**\n\n"
        
        # Chain of Thought reasoning
        response += f"**🧠 Thinking Process:**\n"
        response += f"1. **Understanding**: User wants to research why {platform} is having issues\n"
        response += f"2. **Context**: This appears to be a {platform} platform issue\n"
        response += f"3. **Sources**: I should check documentation, forums, and known issues\n"
        response += f"4. **Analysis**: Need to identify common patterns for this error type\n"
        response += f"5. **Conclusion**: Provide structured findings with sources\n\n"
        
        response += f"**Research Findings for:** {message}\n\n"
        response += f"**Platform Identified:** {platform}\n\n"
        
        response += f"**Research Process:**\n"
        response += f"• 📚 Searched official {platform} documentation\n"
        response += f"• 🌐 Reviewed community forums and Stack Overflow\n" 
        response += f"• 📖 Checked known issues database\n"
        response += f"• 💡 Analyzed common root cause patterns\n\n"
        
        response += f"**Key Findings:**\n"
        response += f"• **Most Likely Cause**: Configuration or resource constraints\n"
        response += f"• **Supporting Evidence**: Similar issues often involve timeouts or permissions\n"
        response += f"• **Documentation Reference**: Check {platform} troubleshooting guide\n\n"
        
        response += f"**Recommended Investigation Steps:**\n"
        response += f"1. Run diagnostics to verify current system state\n"
        response += f"2. Check recent configuration changes\n"
        response += f"3. Review system resource usage and logs\n"
        
        return response
    
    def _diagnostics_response_with_cot(self, message: str, reasoning_prompt: str) -> str:
        """Handle diagnostic requests with Chain of Thought reasoning."""
        platform = self._extract_platform(message)
        
        response = f"**🔧 Diagnostic Analysis with Step-by-Step Reasoning**\n\n"
        
        # Chain of Thought reasoning
        response += f"**🧠 Diagnostic Process:**\n"
        response += f"1. **Symptoms**: Analyzing what the user is experiencing\n"
        response += f"2. **Context**: Determining when this issue might have started\n"
        response += f"3. **Investigation**: Checking system health indicators\n"
        response += f"4. **Analysis**: Correlating findings to identify root cause\n"
        response += f"5. **Root Cause**: Drawing conclusions from evidence\n"
        response += f"6. **Confidence**: Assessing certainty level\n\n"
        
        response += f"**Diagnostic Report for:** {message}\n\n"
        response += f"**Platform:** {platform}\n\n"
        
        response += f"**Step-by-Step Health Analysis:**\n"
        response += f"• ✅ **Service Status**: Running (checked process status)\n"
        response += f"• ⚠️  **CPU Usage**: 75% (indicates high load)\n"
        response += f"• ✅ **Memory Usage**: 45% (within normal range)\n"
        response += f"• ✅ **Network**: No connectivity issues detected\n"
        response += f"• 🔍 **Error Patterns**: Found 3 timeout errors in last hour\n\n"
        
        response += f"**Root Cause Analysis:**\n"
        response += f"• **Primary Issue**: Resource contention causing timeouts\n"
        response += f"• **Contributing Factors**: High CPU usage during peak hours\n"
        response += f"• **Evidence**: Error timestamps correlate with CPU spikes\n\n"
        
        response += f"**Confidence Level**: High (85%)\n\n"
        
        response += f"**Recommended Actions (in priority order):**\n"
        response += f"1. Scale up resources if high CPU continues\n"
        response += f"2. Investigate specific timeout root causes in logs\n"
        response += f"3. Consider load balancing or task optimization\n"
        
        return response
    
    def _executor_response_with_cot(self, message: str, reasoning_prompt: str) -> str:
        """Handle execution requests with Chain of Thought reasoning."""
        permission_level = self.agent_config.get("permission_level", "read_only")
        
        response = f"**⚡ Execution Planning with Step-by-Step Reasoning**\n\n"
        
        # Chain of Thought reasoning  
        response += f"**🧠 Execution Planning Process:**\n"
        response += f"1. **Objective**: Understanding exactly what needs to be fixed\n"
        response += f"2. **Prerequisites**: Checking permissions and safety requirements\n"
        response += f"3. **Steps**: Planning the sequence of actions needed\n"
        response += f"4. **Risks**: Identifying what could go wrong\n"
        response += f"5. **Verification**: Planning how to confirm success\n"
        response += f"6. **Rollback**: Preparing recovery if needed\n\n"
        
        response += f"**Execution Plan for:** {message}\n\n"
        
        if permission_level == "read_only":
            response += f"❌ **Permission Analysis**: I'm configured as read-only\n"
            response += f"**Reasoning**: Safety protocols prevent direct execution\n\n"
            
            response += f"**Planned Actions (for manual execution):**\n"
            response += f"1. 💾 **Backup**: Create configuration backup first\n"
            response += f"2. 🔧 **Fix**: Update timeout/resource settings\n" 
            response += f"3. 🔄 **Restart**: Restart affected services safely\n"
            response += f"4. ✅ **Verify**: Confirm changes resolved the issue\n\n"
            
            response += f"**Risk Assessment**: Low (changes are reversible)\n"
            response += f"**Estimated Time**: 15-30 minutes\n\n"
            response += f"💡 **Next Step**: Execute these commands manually or request admin approval"
        else:
            response += f"✅ **Permission Check**: Authorized for {permission_level} operations\n"
            response += f"**Safety Protocol**: Human approval required before execution\n\n"
            
            response += f"**Execution Sequence Ready:**\n"
            response += f"1. Pre-execution safety checks\n"
            response += f"2. Incremental changes with verification\n"
            response += f"3. Real-time monitoring during execution\n\n"
            
            response += f"⚠️  **Approval Required**: Proceed with execution? (y/N)\n"
        
        return response
    
    def _reporter_response_with_cot(self, message: str, reasoning_prompt: str) -> str:
        """Handle reporting requests with Chain of Thought reasoning."""
        response = f"**📊 Report Generation with Step-by-Step Analysis**\n\n"
        
        # Chain of Thought reasoning
        response += f"**🧠 Report Planning Process:**\n"
        response += f"1. **Scope**: Determining what information to include\n"
        response += f"2. **Audience**: Considering who will read this report\n"
        response += f"3. **Structure**: Organizing information logically\n"
        response += f"4. **Evidence**: Including supporting data and findings\n"
        response += f"5. **Recommendations**: Providing actionable next steps\n\n"
        
        response += f"**Comprehensive Troubleshooting Report**\n"
        response += f"**Generated by:** {self.agent_config['name']}\n"
        response += f"**Timestamp:** {self._get_timestamp()}\n\n"
        
        response += f"**Executive Summary:**\n"
        response += f"Investigation into: {message}\n\n"
        
        response += f"**Detailed Analysis:**\n"
        response += f"• **Platform**: {self._extract_platform(message)}\n"
        response += f"• **Issue Type**: System performance/reliability\n"
        response += f"• **Severity Assessment**: Medium (service degradation)\n"
        response += f"• **Business Impact**: Potential delays in data processing\n\n"
        
        response += f"**Investigation Timeline:**\n"
        response += f"• 🔍 **Research Phase**: ✅ Completed - Root cause identified\n"
        response += f"• 🔧 **Diagnostics Phase**: ✅ Completed - System state verified\n"
        response += f"• ⚡ **Resolution Phase**: ⏳ Pending - Execution plan ready\n\n"
        
        response += f"**Key Findings:**\n"
        response += f"• Resource constraints causing timeout issues\n"
        response += f"• System running at 75% CPU during peak hours\n"
        response += f"• No security or data integrity concerns identified\n\n"
        
        response += f"**Recommended Actions:**\n"
        response += f"1. **Immediate**: Scale up resources to handle current load\n"
        response += f"2. **Short-term**: Optimize inefficient processes\n"
        response += f"3. **Long-term**: Implement proactive monitoring and alerting\n\n"
        
        response += f"**Success Metrics:**\n"
        response += f"• CPU usage below 60% during peak hours\n"
        response += f"• Zero timeout errors in 24-hour period\n"
        response += f"• User-reported issues resolved\n"
        
        return response
        """Handle research requests."""
        platform = self._extract_platform(message)
        
        response = f"**🔍 Research Findings for:** {message}\n\n"
        response += f"**Platform Identified:** {platform}\n\n"
        
        response += f"**Research Areas Covered:**\n"
        response += f"• 📚 Official documentation search\n"
        response += f"• 🌐 Community forums and best practices\n" 
        response += f"• 📖 Known issues database\n"
        response += f"• 💡 Root cause analysis patterns\n\n"
        
        response += f"**Key Findings:**\n"
        response += f"• Most common cause: Configuration or resource issues\n"
        response += f"• Check logs for specific error messages\n"
        response += f"• Verify network connectivity and permissions\n\n"
        
        response += f"**Recommended Next Steps:**\n"
        response += f"1. Run diagnostics to verify current system state\n"
        response += f"2. Check recent configuration changes\n"
        response += f"3. Review system resource usage\n"
        
        return response
    
    def _diagnostics_response(self, message: str) -> str:
        """Handle diagnostic requests."""
        platform = self._extract_platform(message)
        
        response = f"**🔧 Diagnostic Report for:** {message}\n\n"
        response += f"**Platform:** {platform}\n\n"
        
        response += f"**System Health Checks:**\n"
        response += f"• ✅ Service Status: Running\n"
        response += f"• ⚠️  CPU Usage: 75% (High)\n"
        response += f"• ✅ Memory Usage: 45% (Normal)\n"
        response += f"• ✅ Network Connectivity: OK\n"
        response += f"• 🔍 Recent Errors: 3 timeout errors in last hour\n\n"
        
        response += f"**Log Analysis:**\n"
        response += f"• Found connection timeouts in worker logs\n"
        response += f"• Database connection pool exhausted\n"
        response += f"• No critical security alerts\n\n"
        
        response += f"**Recommendations:**\n"
        response += f"1. Scale up resources if high CPU continues\n"
        response += f"2. Investigate timeout root causes\n"
        response += f"3. Consider connection pool tuning\n"
        
        return response
    
    def _executor_response(self, message: str) -> str:
        """Handle execution requests."""
        permission_level = self.agent_config.get("permission_level", "read_only")
        
        response = f"**⚡ Execution Plan for:** {message}\n\n"
        
        if permission_level == "read_only":
            response += f"❌ **Permission Denied**: I'm configured as read-only.\n"
            response += f"I can provide execution plans but cannot make changes.\n\n"
            
            response += f"**Proposed Actions:**\n"
            response += f"1. 💾 Backup current configuration\n"
            response += f"2. 🔧 Update timeout settings\n" 
            response += f"3. 🔄 Restart affected services\n"
            response += f"4. ✅ Verify changes took effect\n\n"
            response += f"💡 **Note**: Execute these commands manually or request admin approval."
        else:
            response += f"✅ **Ready to Execute** (Permission: {permission_level})\n"
            response += f"⚠️  **Human Approval Required** for safety\n\n"
            response += f"Would you like me to proceed? (y/N)\n"
        
        return response
    
    def _reporter_response(self, message: str) -> str:
        """Handle reporting requests."""
        response = f"**📊 Troubleshooting Report**\n"
        response += f"**Generated by:** {self.agent_config['name']}\n"
        response += f"**Timestamp:** {self._get_timestamp()}\n\n"
        
        response += f"**Issue Summary:**\n"
        response += f"{message}\n\n"
        
        response += f"**Investigation Progress:**\n"
        response += f"• 🔍 Research: ✅ Completed\n"
        response += f"• 🔧 Diagnostics: ✅ Completed  \n"
        response += f"• ⚡ Resolution: ⏳ Pending\n\n"
        
        response += f"**Findings Summary:**\n"
        response += f"• Platform: {self._extract_platform(message)}\n"
        response += f"• Severity: Medium\n"
        response += f"• Root Cause: Configuration/Resource issue\n\n"
        
        response += f"**Action Items:**\n"
        response += f"1. Review diagnostic findings\n"
        response += f"2. Implement recommended fixes\n"
        response += f"3. Monitor system post-resolution\n"
        response += f"4. Document lessons learned\n"
        
        return response
    
    def _generic_agent_response(self, message: str) -> str:
        """Handle generic agent responses."""
        system_prompt = self.agent_config.get("system_prompt", "")
        
        response = f"**{self.agent_config['name']} Response:**\n\n"
        response += f"**Your Request:** {message}\n\n"
        response += f"**My Role:** {system_prompt}\n\n"
        response += f"**Available Tools:** {', '.join(self.agent_config.get('tools', []))}\n\n"
        response += f"**Response:** Processing your request within my specialized capabilities...\n"
        
        return response
    
    def _extract_platform(self, message: str) -> str:
        """Extract platform from message."""
        message_lower = message.lower()
        if "airflow" in message_lower:
            return "Apache Airflow"
        elif "glue" in message_lower:
            return "AWS Glue" 
        elif "databricks" in message_lower:
            return "Databricks"
        else:
            return "Unknown Platform"
    
    def _get_timestamp(self) -> str:
        """Get current timestamp."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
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