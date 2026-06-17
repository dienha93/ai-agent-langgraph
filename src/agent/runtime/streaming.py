"""Token streaming and message processing for interactive/debug modes."""

from typing import Any
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage
from agent.core.logging import _open_subagent_log
from agent.runtime.usage import UsageTracker
from agent.runtime.message_processor import (
    AIBufferAccumulator, is_handoff_message,
    log_tool_call, log_tool_result, extract_node_label,
)


class StreamingManager:
    """Manages token-level streaming for interactive and debug modes."""
    
    def __init__(self, usage_tracker: UsageTracker):
        self.usage_tracker = usage_tracker
    
    def process_single_query_stream(self, graph: Any, message: str, config: dict) -> str:
        """Single query streaming — collect all tokens, print final answer."""
        print("\033[90m⏳ Thinking...\033[0m", flush=True)
        print("\033[1mAgent:\033[0m ", end="", flush=True)
        
        all_tokens = []
        for chunk in graph.stream(
            {"messages": [HumanMessage(content=message)]},
            config,
            stream_mode="messages",
        ):
            msg_chunk, metadata = chunk
            if msg_chunk.content and not is_handoff_message(msg_chunk.content):
                all_tokens.append(msg_chunk.content)
        
        final = all_tokens[-1] if all_tokens else ""
        if final:
            print(final)
        print()
        return final
    
    def process_interactive_stream(self, graph: Any, message: str, config: dict) -> tuple[str, int, int]:
        """Interactive streaming with logging. Returns (answer, input_tokens, output_tokens)."""
        log_file = _open_subagent_log()
        print("\033[90m  ⏳ Thinking...\033[0m", flush=True)
        print("\033[1mAgent:\033[0m ", end="", flush=True)
        
        all_tokens = []
        input_tokens = 0
        output_tokens = 0
        
        for chunk in graph.stream(
            {"messages": [HumanMessage(content=message)]},
            config,
            stream_mode="messages",
        ):
            msg_chunk, metadata = chunk
            node = metadata.get("langgraph_node", "?")
            name = getattr(msg_chunk, "name", None) or node
            
            usage_in, usage_out = self.usage_tracker.extract_usage_from_message(msg_chunk)
            input_tokens += usage_in
            output_tokens += usage_out
            
            tool_calls = getattr(msg_chunk, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    log_tool_call(log_file, name, tc)
            
            if msg_chunk.content:
                if is_handoff_message(msg_chunk.content):
                    log_file.write(f"[HANDOFF]   [{name}] {msg_chunk.content}\n")
                elif tool_calls:
                    log_file.write(f"[THINKING]  [{name}] {msg_chunk.content}\n")
                else:
                    all_tokens.append(msg_chunk.content)
        
        final_answer = all_tokens[-1] if all_tokens else ""
        if final_answer:
            print(final_answer)
        print()
        
        log_file.close()
        print(f"\033[90m  📄 Log: {log_file.name}\033[0m")
        return final_answer, input_tokens, output_tokens
    
    def process_debug_stream(self, graph: Any, message: str, config: dict) -> tuple[str, int, int]:
        """Debug streaming with full LLM I/O display."""
        log_file = _open_subagent_log()
        accumulator = AIBufferAccumulator()
        final_answer = ""
        input_tokens = 0
        output_tokens = 0
        
        self._print_debug_header(log_file.name)
        
        for namespace, chunk in graph.stream(
            {"messages": [HumanMessage(content=message)]},
            config,
            stream_mode="messages",
            subgraphs=True,
        ):
            msg_chunk, metadata = chunk
            label = extract_node_label(metadata, msg_chunk, namespace)
            
            if isinstance(msg_chunk, AIMessage):
                usage_in, usage_out = self.usage_tracker.extract_usage_from_message(msg_chunk)
                input_tokens += usage_in
                output_tokens += usage_out
                
                if msg_chunk.tool_calls:
                    final_answer = self._flush_debug_buffer(accumulator, log_file, final_answer)
                    accumulator.has_tool_call = True
                    for tc in msg_chunk.tool_calls:
                        line = f"{label} → {tc['name']}({tc.get('args', {})})"
                        print(f"\033[33m  {line}\033[0m")
                        log_file.write(f"[TOOL_CALL] {line}\n")
                
                if msg_chunk.content:
                    accumulator.append(msg_chunk.content, label)
            else:
                final_answer = self._flush_debug_buffer(accumulator, log_file, final_answer)
                self._print_debug_non_ai(msg_chunk, label, log_file)
        
        final_answer = self._flush_debug_buffer(accumulator, log_file, final_answer)
        log_file.close()
        print(f"\033[36m{'─' * 60}\033[0m")
        
        return final_answer, input_tokens, output_tokens
    
    def _flush_debug_buffer(self, accumulator: AIBufferAccumulator, log_file, current_answer: str) -> str:
        """Flush AI buffer with debug display. Returns updated final_answer."""
        if not accumulator.has_content:
            return current_answer
        
        text, label, had_tool_call = accumulator.flush()
        if is_handoff_message(text):
            print(f"\033[90m  {label} {text}\033[0m")
            log_file.write(f"[HANDOFF]   {label} {text}\n")
        elif had_tool_call:
            print(f"\033[94m  {label} 💭 {text[:500]}\033[0m")
            log_file.write(f"[THINKING]  {label} {text}\n")
        else:
            print(f"\033[32m  {label} ← {text[:500]}\033[0m")
            log_file.write(f"[RESPONSE]  {label} {text}\n")
            return text
        return current_answer
    
    def _print_debug_header(self, log_path: str):
        print(f"\033[36m{'─' * 60}\033[0m")
        print(f"\033[36m  DEBUG MODE — Full LLM I/O (subgraphs=True)\033[0m")
        print(f"\033[36m  Log file: {log_path}\033[0m")
        print(f"\033[36m{'─' * 60}\033[0m")
    
    def _print_debug_non_ai(self, msg, label: str, log_file):
        """Print and log non-AI messages in debug mode."""
        if isinstance(msg, SystemMessage):
            content = (msg.content or "")[:150]
            print(f"\033[90m  {label} system: {content}\033[0m")
            log_file.write(f"[SYSTEM]    {label} {content}\n")
        elif isinstance(msg, HumanMessage):
            content = (msg.content or "")[:200]
            print(f"\033[36m  {label} human: {content}\033[0m")
            log_file.write(f"[HUMAN]     {label} {content}\n")
        elif isinstance(msg, ToolMessage):
            content = (msg.content or "")[:200]
            print(f"\033[35m  {label} tool_result: {content}\033[0m")
            log_file.write(f"[TOOL_RESULT] {label} {content}\n")
