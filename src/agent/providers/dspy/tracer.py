"""Conversation Tracer — captures all LLM interactions for DSPy optimization.

Writes every system prompt + user message + agent response to a JSONL file.
This gives you visibility into agent-to-agent communication and training data for DSPy.
"""

import json
from datetime import datetime
from pathlib import Path


class ConversationTracer:
    """Captures agent conversations to JSONL files for DSPy training data."""

    def __init__(self, output_dir: str = "traces"):
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._file = self._dir / f"trace_{ts}.jsonl"
        self._handle = open(self._file, "a", encoding="utf-8")

    def trace(self, agent_name: str, role: str, content: str, metadata: dict | None = None):
        """Write a single message to the trace file.

        Args:
            agent_name: Which agent (supervisor, researcher, diagnostics, etc.)
            role: system | user | assistant | tool_call | tool_result
            content: The message content
            metadata: Optional extra data (tool name, token count, etc.)
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "agent": agent_name,
            "role": role,
            "content": content,
        }
        if metadata:
            entry["metadata"] = metadata
        self._handle.write(json.dumps(entry) + "\n")
        self._handle.flush()

    def close(self):
        self._handle.close()

    @property
    def path(self) -> str:
        return str(self._file)


def traces_to_dspy_examples(trace_path: str, agent_name: str) -> str:
    """Convert a trace file into DSPy training JSONL for a specific agent.

    Extracts (system_prompt, user_input) → agent_output pairs.
    Output file: traces/<agent>_examples.jsonl

    Args:
        trace_path: Path to trace JSONL file
        agent_name: Agent to extract examples for

    Returns:
        Path to generated examples JSONL
    """
    messages = []
    for line in Path(trace_path).read_text().splitlines():
        if line.strip():
            messages.append(json.loads(line))

    # Group by agent, find user→assistant pairs
    examples = []
    current_system = ""
    current_user = ""

    for msg in messages:
        if msg["agent"] != agent_name:
            continue
        if msg["role"] == "system":
            current_system = msg["content"]
        elif msg["role"] == "user":
            current_user = msg["content"]
        elif msg["role"] == "assistant" and current_user:
            examples.append({
                "system_prompt": current_system[:500],
                "input": current_user,
                "output": msg["content"],
            })
            current_user = ""

    # Write examples
    out_path = Path(trace_path).parent / f"{agent_name}_examples.jsonl"
    with open(out_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    return str(out_path)
