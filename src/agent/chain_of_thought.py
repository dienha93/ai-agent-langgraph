"""Chain of Thought prompt patterns without DSPy."""

from typing import Dict, Any


class ChainOfThoughtPrompts:
    """Chain of Thought prompt patterns for different agent types."""
    
    @staticmethod
    def wrap_with_cot(original_prompt: str, task_type: str = "general") -> str:
        """Wrap any prompt with Chain of Thought reasoning."""
        
        cot_patterns = {
            "research": """
Before providing your final response, think through this step by step:

1. **Understanding**: What exactly is being asked?
2. **Context**: What relevant information do I need?
3. **Sources**: Where should I look for information?
4. **Analysis**: What does the information tell me?
5. **Conclusion**: What is my final answer?

Let me work through this systematically:

""",
            "diagnostics": """
Let me diagnose this issue step by step:

1. **Symptoms**: What are the observable problems?
2. **Context**: When did this start? What changed?
3. **Investigation**: What should I check first?
4. **Analysis**: What do the findings suggest?
5. **Root Cause**: What is the underlying issue?
6. **Confidence**: How certain am I?

Working through this methodically:

""",
            "execution": """
Before taking any action, let me plan this carefully:

1. **Objective**: What exactly needs to be done?
2. **Prerequisites**: What conditions must be met?
3. **Steps**: What is the sequence of actions?
4. **Risks**: What could go wrong?
5. **Verification**: How will I know if it worked?
6. **Rollback**: What if I need to undo changes?

Let me think through this execution plan:

""",
            "general": """
Let me think through this step by step:

1. **Problem**: What is the core issue?
2. **Context**: What relevant information do I have?
3. **Options**: What are possible approaches?
4. **Analysis**: What are the pros and cons?
5. **Decision**: What is the best path forward?

Working through this systematically:

"""
        }
        
        cot_prefix = cot_patterns.get(task_type, cot_patterns["general"])
        
        return f"""{original_prompt}

{cot_prefix}

Now, applying this reasoning to your request:
"""

    @staticmethod
    def create_cot_agent_prompt(role: str, description: str, system_prompt: str) -> str:
        """Create a Chain of Thought enabled agent prompt."""
        
        role_patterns = {
            "researcher": "research",
            "diagnostics": "diagnostics", 
            "executor": "execution"
        }
        
        task_type = role_patterns.get(role, "general")
        
        enhanced_prompt = f"""{system_prompt}

## Reasoning Approach
Always use step-by-step reasoning for complex requests. Think through your approach systematically before providing your final response.

{ChainOfThoughtPrompts.wrap_with_cot("", task_type)}"""
        
        return enhanced_prompt


def add_cot_to_agent_config(agent_config: Dict[str, Any], role: str) -> Dict[str, Any]:
    """Add Chain of Thought reasoning to agent configuration."""
    
    if "system_prompt" in agent_config:
        original_prompt = agent_config["system_prompt"]
        enhanced_prompt = ChainOfThoughtPrompts.create_cot_agent_prompt(
            role, 
            agent_config.get("description", ""),
            original_prompt
        )
        agent_config["system_prompt"] = enhanced_prompt
    
    return agent_config


# Example usage for your simple_agent.py
def enhance_agent_with_cot(agent_role: str, message: str) -> str:
    """Add CoT reasoning to agent responses."""
    
    cot_wrapper = ChainOfThoughtPrompts()
    
    # Map roles to reasoning types
    reasoning_map = {
        "researcher": "research",
        "diagnostics": "diagnostics",
        "executor": "execution",
        "reporter": "general"
    }
    
    task_type = reasoning_map.get(agent_role, "general")
    
    # Create reasoning prompt
    reasoning_prompt = f"""
{cot_wrapper.wrap_with_cot("", task_type)}

User Request: {message}

Now let me work through this:
"""
    
    return reasoning_prompt