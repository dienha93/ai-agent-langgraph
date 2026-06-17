"""DSPy History — converts conversation messages to dspy.History."""

import dspy


def messages_to_history(messages: list, window: int = 10) -> dspy.History:
    """Convert LangChain-style messages to dspy.History.

    Args:
        messages: List of message objects with .type/.content or dicts with role/content
        window: Max number of recent messages to include

    Returns:
        dspy.History object
    """
    recent = messages[-window:] if len(messages) > window else messages
    
    history_msgs = []
    for msg in recent:
        if hasattr(msg, "type") and hasattr(msg, "content"):
            # LangChain message object
            role = "user" if msg.type == "human" else "assistant"
            history_msgs.append({"role": role, "content": msg.content or ""})
        elif isinstance(msg, dict):
            history_msgs.append(msg)

    return dspy.History(messages=history_msgs)
