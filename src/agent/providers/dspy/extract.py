"""Trace → DSPy training data extractor.

Reads trace JSONL files, extracts LLM request/response pairs per agent,
and writes them as DSPy-compatible training examples.
"""

import json
from pathlib import Path
from typing import Optional


def extract_training_data(
    trace_dir: str = "traces",
    agent_name: str = "",
    output_path: str = "",
) -> str:
    """Extract LLM request/response pairs from traces into DSPy training JSONL.

    Each example has: input (what was sent to LLM) and output (what LLM responded).
    This is what DSPy needs to optimize the system prompt.

    Args:
        trace_dir: Directory containing trace JSONL files
        agent_name: Filter by agent (empty = all agents)
        output_path: Where to write the examples (default: data/<agent>_train.jsonl)
    """
    trace_path = Path(trace_dir)
    if not trace_path.exists():
        print(f"❌ Trace directory not found: {trace_dir}")
        return ""

    # Collect all LLM interactions from all trace files
    interactions = []  # list of {system_prompt, user_input, response, agent}

    for trace_file in sorted(trace_path.glob("trace_*.jsonl")):
        entries = [json.loads(l) for l in trace_file.read_text().splitlines() if l.strip()]

        current_system = ""
        current_user = ""
        current_agent = ""

        for entry in entries:
            role = entry.get("role", "")

            if role == "request:system":
                current_system = entry["content"]
                current_agent = entry["agent"].replace("llm:", "")
            elif role == "request:human":
                current_user = entry["content"]
            elif role == "response" and current_user:
                interactions.append({
                    "system_prompt": current_system[:500],
                    "input": current_user,
                    "output": entry["content"],
                    "agent": current_agent,
                })
                current_user = ""

    # Filter by agent if specified
    if agent_name:
        # Match agent name in the LLM model string or system prompt content
        filtered = []
        for i in interactions:
            if agent_name in i.get("agent", ""):
                filtered.append(i)
            elif agent_name in i.get("system_prompt", "").lower():
                filtered.append(i)
        interactions = filtered

    if not interactions:
        print(f"❌ No LLM interactions found{f' for agent {agent_name}' if agent_name else ''}")
        return ""

    # Write training examples
    if not output_path:
        name = agent_name or "all"
        output_path = f"data/{name}_train.jsonl"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for i in interactions:
            # DSPy format: input fields → output fields
            example = {"input": i["input"], "output": i["output"]}
            f.write(json.dumps(example) + "\n")

    print(f"\n{'─' * 40}")
    print(f"  ✅ Extracted {len(interactions)} training examples")
    print(f"  Agent: {agent_name or 'all'}")
    print(f"  Traces: {len(list(trace_path.glob('trace_*.jsonl')))} files")
    print(f"  Saved: {output_path}")
    print(f"{'─' * 40}\n")

    return output_path
