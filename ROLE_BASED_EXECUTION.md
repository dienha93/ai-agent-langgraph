# Role-Based Agent Execution Guide

Your AI Agent LangGraph project now supports running as **specific agent roles** instead of always using the orchestrator.

## Available Agent Roles

### 🔍 **Researcher** (`--role researcher`)
- **Purpose**: Research data platform issues and find root causes
- **Use for**: "Why is this failing?", "What causes this error?", "Find documentation"
- **Tools**: `search_web`, `fs_read`
- **Permission**: Read-only

### 🔧 **Diagnostics** (`--role diagnostics`) 
- **Purpose**: Diagnose issues by checking logs and system status
- **Use for**: "Check status", "Verify logs", "System health check"
- **Tools**: `fs_read`, `check_dag_status`, `get_job_status`, `get_cluster_info`
- **Permission**: Read-only

### ⚡ **Executor** (`--role executor`)
- **Purpose**: Execute fixes and modifications
- **Use for**: "Fix this issue", "Restart service", "Update configuration"
- **Tools**: `trigger_dag`, `clear_task`, `restart_job`, `start_glue_job`
- **Permission**: Write (requires approval)

### 📊 **Reporter** (`--role reporter`)
- **Purpose**: Generate reports and summaries
- **Use for**: "Create report", "Summarize findings", "Document resolution"
- **Tools**: Various reporting tools
- **Permission**: Read-only

## Usage Examples

### Single Query Mode
```bash
# Research mode
uv run agent --role researcher --chat "Why is my Airflow DAG timing out?"

# Diagnostics mode  
uv run agent --role diagnostics --chat "Check status of my Glue job"

# Executor mode
uv run agent --role executor --chat "Restart failed DAG tasks"

# Reporter mode
uv run agent --role reporter --chat "Generate summary of today's issues"
```

### Interactive Mode
```bash
# Start interactive session as researcher
uv run agent --role researcher

# Start as diagnostics agent
uv run agent --role diagnostics

# Start as executor (requires approvals)
uv run agent --role executor
```

### Orchestrator Mode (Default)
```bash
# Multi-agent orchestrator (coordinates all roles)
uv run agent --chat "My pipeline is broken, help me fix it"
uv run agent  # Interactive orchestrator mode
```

## When to Use Each Mode

### Use **Researcher** when:
- You need to understand WHY something is failing
- Looking for documentation or best practices
- Investigating root causes
- Learning about error messages

### Use **Diagnostics** when:
- You want to CHECK current system state
- Verifying if a fix worked
- Monitoring system health
- Reading logs and metrics

### Use **Executor** when:
- You know WHAT needs to be fixed
- Ready to make changes
- Need to restart/trigger jobs
- Implementing specific solutions

### Use **Reporter** when:
- You need documentation of what happened
- Creating incident reports
- Summarizing investigation findings
- Sharing results with team

### Use **Orchestrator** when:
- You want the system to decide which agents to use
- Complex problems requiring multiple agents
- End-to-end troubleshooting workflow
- You're not sure which specific role you need

## Benefits of Role-Based Execution

1. **🎯 Focused Responses**: Each agent gives specialized, relevant answers
2. **🛡️ Permission Control**: Read-only vs write permissions based on role
3. **🚀 Faster Results**: Skip orchestration overhead for simple tasks
4. **🔧 Tool Specialization**: Each role has access to specific, relevant tools
5. **📚 Better Learning**: Understand what each type of agent does

## Configuration

Agent roles are defined in `agents.toml`. You can:
- Modify existing agent capabilities
- Add new agent roles
- Configure tools and permissions per role
- Set up DSPy optimization per role

## Integration with DSPy

Each agent role can be enhanced with DSPy:
- Specialized signatures for each role
- Role-specific training data
- Optimized prompts for agent tasks
- Continuous learning from feedback

Your project now gives you the flexibility to use the right agent for the job! 🎉