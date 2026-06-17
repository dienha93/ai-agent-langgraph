"""Generic stream message processing — shared logic for all execution modes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, IO

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage
from agent.runtime.usage import UsageTracker

_HANDOFF_PREFIXES = ("Successfully transferred", "Transferring back")


@dataclass
class StreamResult:
    """Result from processing a stream."""
    final_answer: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class AIBufferAccumulator:
    """Accumulates streamed AI token chunks into complete messages."""

    def __init__(self):
        self.buffer = ""
        self.label = ""
        self.has_tool_call = False

    def append(self, content: str, label: str = ""):
        """Add content to buffer."""
        self.buffer += content
        if not self.label and label:
            self.label = label

    def flush(self) -> tuple[str, str, bool]:
        """Flush buffer. Returns (text, label, had_tool_call). Resets state."""
        text = self.buffer.strip()
        label = self.label
        had_tool_call = self.has_tool_call
        self.buffer = ""
        self.label = ""
        self.has_tool_call = False
        return text, label, had_tool_call

    @property
    def has_content(self) -> bool:
        return bool(self.buffer.strip())


def is_handoff_message(content: str) -> bool:
    """Check if content is an agent handoff message (not user-facing)."""
    return content.startswith(_HANDOFF_PREFIXES)


def extract_node_label(metadata: dict, msg, namespace: tuple = ()) -> str:
    """Build a display label from stream metadata."""
    node = metadata.get("langgraph_node", "?")
    agent_name = getattr(msg, "name", None) or node
    ns_prefix = f"{':'.join(namespace)}>" if namespace else ""
    return f"{ns_prefix}[{agent_name}]"


def log_tool_call(log_file: IO, label: str, tool_call: dict):
    """Write a tool call to log file."""
    log_file.write(f"[TOOL_CALL] [{label}] → {tool_call['name']}({tool_call.get('args', {})})\n")


def log_tool_result(log_file: IO, label: str, content: str):
    """Write a tool result to log file."""
    log_file.write(f"[TOOL_RESULT] [{label}] {content[:200]}\n")


def log_response(log_file: IO, label: str, content: str):
    """Write a response to log file."""
    log_file.write(f"[RESPONSE] [{label}] {content[:500]}\n")


def process_stream_for_tokens(graph: Any, message: str, config: dict,
                              usage_tracker: UsageTracker) -> StreamResult:
    """Process a graph stream with subgraphs, tracking all tokens and extracting final answer.
    
    Generic function used by both normal and interactive modes.
    Does NOT handle UI (no printing) — caller handles display.
    """
    result = StreamResult()
    accumulator = AIBufferAccumulator()

    for namespace, chunk in graph.stream(
        {"messages": [HumanMessage(content=message)]},
        config,
        stream_mode="messages",
        subgraphs=True,
    ):
        msg_chunk, metadata = chunk
        node = metadata.get("langgraph_node", "?")

        if isinstance(msg_chunk, AIMessage):
            # Track usage
            usage_in, usage_out = usage_tracker.extract_usage_from_message(msg_chunk)
            result.input_tokens += usage_in
            result.output_tokens += usage_out

            if msg_chunk.tool_calls:
                accumulator.buffer = ""
                accumulator.has_tool_call = True

            if msg_chunk.content:
                if is_handoff_message(msg_chunk.content):
                    accumulator.buffer = ""
                else:
                    accumulator.append(msg_chunk.content, node)
        else:
            # Non-AI: flush buffer as complete response
            if accumulator.has_content:
                text, _, _ = accumulator.flush()
                result.final_answer = text
            
    # Flush any remaining
    if accumulator.has_content:
        text, _, _ = accumulator.flush()
        result.final_answer = text

    return result
