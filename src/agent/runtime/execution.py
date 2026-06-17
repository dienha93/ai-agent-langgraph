"""Graph execution management with status display and logging."""

from typing import Any
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from agent.runtime.usage import UsageTracker
from agent.runtime.ui import NodeProgressDisplay
from agent.runtime.message_processor import (
    AIBufferAccumulator, StreamResult, is_handoff_message,
    log_tool_call, log_tool_result, log_response,
)
from agent.core.logging import _open_subagent_log
from agent.providers.dspy.tracer import ConversationTracer


class ExecutionManager:
    """Manages graph execution with status display and logging."""
    
    def __init__(self, usage_tracker: UsageTracker, tracer: ConversationTracer | None = None):
        self.usage_tracker = usage_tracker
        self.progress_display = NodeProgressDisplay()
        self.tracer = tracer or ConversationTracer()
    
    def invoke_with_status(self, graph: Any, message: str, config: dict, 
                          debug: bool = False, model: str = "") -> str:
        """Invoke graph with status display and logging."""
        if debug:
            return self._invoke_debug_mode(graph, message, config, model)
        return self._invoke_normal_mode(graph, message, config, model)
    
    def _invoke_debug_mode(self, graph: Any, message: str, config: dict, model: str) -> str:
        """Invoke with full debug logging."""
        import logging as _logging
        for noisy in ("openai", "httpx", "hickory_net", "mem0", "qdrant_client"):
            _logging.getLogger(noisy).setLevel(_logging.WARNING)
        
        from agent.runtime.streaming import StreamingManager
        streaming_manager = StreamingManager(self.usage_tracker)
        final_answer, input_tokens, output_tokens = streaming_manager.process_debug_stream(
            graph, message, config
        )
        
        if final_answer:
            print(f"\n\033[1mAgent:\033[0m {final_answer}\n")
        self.usage_tracker.print_usage(input_tokens, output_tokens)
        return final_answer
    
    def _invoke_normal_mode(self, graph: Any, message: str, config: dict, model: str) -> str:
        """Invoke with spinner and file log. Tracks ALL tokens (including sub-agents)."""
        from agent.providers.dspy.llm_callback import LLMTraceCallback
        
        log_file = _open_subagent_log()
        accumulator = AIBufferAccumulator()
        result = StreamResult()
        
        # Attach LLM callback to capture full request/response
        llm_callback = LLMTraceCallback(self.tracer)
        run_config = {**config, "callbacks": [llm_callback]}
        
        self.progress_display.start_thinking()
        self.tracer.trace("user", "user", message)
        
        try:
            for namespace, chunk in graph.stream(
                {"messages": [HumanMessage(content=message)]},
                run_config,
                stream_mode="messages",
                subgraphs=True,
            ):
                msg_chunk, metadata = chunk
                node = metadata.get("langgraph_node", "?")
                agent_name = getattr(msg_chunk, "name", None) or node
                ns = ":".join(namespace) if namespace else ""
                trace_agent = f"{ns}>{agent_name}" if ns else agent_name
                
                self.progress_display.show_node_progress(node)
                
                # Trace non-streaming messages immediately (system, user, tool)
                if isinstance(msg_chunk, SystemMessage):
                    self.tracer.trace(trace_agent, "system", msg_chunk.content or "")
                elif isinstance(msg_chunk, HumanMessage):
                    self.tracer.trace(trace_agent, "user", msg_chunk.content or "")
                elif isinstance(msg_chunk, AIMessage):
                    if msg_chunk.tool_calls:
                        for tc in msg_chunk.tool_calls:
                            self.tracer.trace(trace_agent, "tool_call", tc["name"], {"args": tc.get("args", {})})
                    # Don't trace individual AI tokens — will trace complete message on flush
                elif isinstance(msg_chunk, ToolMessage):
                    self.tracer.trace(trace_agent, "tool_result", (msg_chunk.content or "")[:1000])
                
                # Process for display and token tracking
                if isinstance(msg_chunk, AIMessage):
                    self._handle_ai_chunk(msg_chunk, node, accumulator, result, log_file)
                else:
                    self._handle_non_ai_chunk(msg_chunk, node, accumulator, result, log_file)
            
            # Flush remaining buffer
            if accumulator.has_content:
                text, label, _ = accumulator.flush()
                result.final_answer = text
                log_response(log_file, label, text)
                self.tracer.trace(label or "agent", "assistant", text)
        finally:
            self.progress_display.stop()
            log_file.close()
        
        self._print_result(log_file.name, result)
        return result.final_answer
    
    def _handle_ai_chunk(self, msg: AIMessage, node: str, 
                         accumulator: AIBufferAccumulator, result: StreamResult, log_file):
        """Handle an AI message chunk — track tokens, buffer content, log tools."""
        usage_in, usage_out = self.usage_tracker.extract_usage_from_message(msg)
        result.input_tokens += usage_in
        result.output_tokens += usage_out
        
        if msg.tool_calls:
            name = getattr(msg, "name", None) or node
            for tc in msg.tool_calls:
                log_tool_call(log_file, name, tc)
            accumulator.buffer = ""
            accumulator.has_tool_call = True
        
        if msg.content:
            if is_handoff_message(msg.content):
                accumulator.buffer = ""
            else:
                accumulator.append(msg.content, node)
    
    def _handle_non_ai_chunk(self, msg: Any, node: str,
                             accumulator: AIBufferAccumulator, result: StreamResult, log_file):
        """Handle non-AI message — flush buffer, log tool results."""
        if accumulator.has_content:
            text, label, _ = accumulator.flush()
            result.final_answer = text
            log_response(log_file, label, text)
            self.tracer.trace(label or node, "assistant", text)
        
        if isinstance(msg, ToolMessage):
            log_tool_result(log_file, node, msg.content or "")
    
    def _print_result(self, log_path: str, result: StreamResult):
        """Print final answer and usage."""
        print(f"\033[90m  📄 Log: {log_path}\033[0m")
        print(f"\033[90m  📊 Trace: {self.tracer.path}\033[0m")
        if result.final_answer:
            print(f"\n\033[1mAgent:\033[0m {result.final_answer}\n")
        else:
            print(f"\n\033[1mAgent:\033[0m (no response)\n")
        self.usage_tracker.print_usage(result.input_tokens, result.output_tokens)
