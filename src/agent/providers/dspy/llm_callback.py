"""LLM Callback — captures full request/response to/from LLM."""

from typing import Any
from langchain_core.callbacks import BaseCallbackHandler
from agent.providers.dspy.tracer import ConversationTracer


class LLMTraceCallback(BaseCallbackHandler):
    """Captures every LLM call: the full prompt sent and the full response received."""

    def __init__(self, tracer: ConversationTracer):
        self.tracer = tracer

    def on_llm_start(self, serialized: dict, prompts: list[str], **kwargs):
        """Called when LLM starts — captures the full prompt/messages sent."""
        invocation = kwargs.get("invocation_params", {})
        model = invocation.get("model_name", invocation.get("model", "unknown"))
        
        # For chat models, messages are in kwargs
        messages = kwargs.get("messages")
        if messages:
            for msg_batch in messages:
                for msg in msg_batch:
                    role = msg.type if hasattr(msg, "type") else "unknown"
                    content = msg.content if hasattr(msg, "content") else str(msg)
                    self.tracer.trace(
                        f"llm:{model}", f"request:{role}", content[:2000],
                        metadata={"model": model}
                    )
        elif prompts:
            for prompt in prompts:
                self.tracer.trace(f"llm:{model}", "request:prompt", prompt[:2000])

    def on_chat_model_start(self, serialized: dict, messages: list, **kwargs):
        """Called when chat model starts — captures all messages sent to LLM."""
        invocation = kwargs.get("invocation_params", {})
        model = invocation.get("model_name", invocation.get("model", "unknown"))

        for msg_batch in messages:
            for msg in msg_batch:
                role = msg.type if hasattr(msg, "type") else "unknown"
                content = msg.content if hasattr(msg, "content") else ""
                # Truncate tool calls display
                tool_calls = getattr(msg, "tool_calls", None)
                meta = {"model": model}
                if tool_calls:
                    meta["tool_calls"] = [tc["name"] for tc in tool_calls]
                self.tracer.trace(f"llm:{model}", f"request:{role}", content[:2000], metadata=meta)

    def on_llm_end(self, response, **kwargs):
        """Called when LLM responds — captures the full response."""
        for gen_list in response.generations:
            for gen in gen_list:
                content = gen.text or ""
                meta = {}
                if hasattr(gen, "message"):
                    msg = gen.message
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        meta["tool_calls"] = [tc["name"] for tc in msg.tool_calls]
                    if hasattr(msg, "usage_metadata") and msg.usage_metadata:
                        meta["usage"] = dict(msg.usage_metadata)
                self.tracer.trace("llm", "response", content[:2000], metadata=meta or None)
