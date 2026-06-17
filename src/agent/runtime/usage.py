"""Token usage tracking and display."""

from dataclasses import dataclass


# Context window sizes (tokens) per model family
_CONTEXT_WINDOWS = {
    "gpt-4o": 128_000, "gpt-4o-mini": 128_000, "gpt-5.4": 128_000,
    "claude-sonnet-4-20250514": 200_000, "claude-3-5-sonnet": 200_000,
    "claude-opus-4-20250514": 200_000,
}
_DEFAULT_CONTEXT_WINDOW = 128_000


@dataclass
class UsageStats:
    """Token usage statistics."""
    input_tokens: int = 0
    output_tokens: int = 0
    session_total: int = 0


class UsageTracker:
    """Tracks and displays token usage with context window visualization."""
    
    def __init__(self, model: str):
        self.model = model
        self.session_total = 0
    
    def get_context_window(self) -> int:
        """Get context window size for the current model."""
        for prefix, size in _CONTEXT_WINDOWS.items():
            if self.model.startswith(prefix):
                return size
        return _DEFAULT_CONTEXT_WINDOW
    
    def add_usage(self, input_tokens: int, output_tokens: int) -> UsageStats:
        """Add token usage and return current stats."""
        self.session_total += input_tokens + output_tokens
        return UsageStats(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            session_total=self.session_total
        )
    
    def print_usage(self, input_tokens: int, output_tokens: int):
        """Print formatted token usage summary."""
        self.session_total += input_tokens + output_tokens
        ctx_window = self.get_context_window()
        pct = (self.session_total / ctx_window) * 100
        bar_len = 20
        filled = int(pct / 100 * bar_len)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\033[90m  ┈ Tokens: ↑{input_tokens} ↓{output_tokens} │ Session: {self.session_total:,}/{ctx_window:,} [{bar}] {pct:.1f}%\033[0m")
    
    def extract_usage_from_message(self, message) -> tuple[int, int]:
        """Extract token usage from a message object."""
        usage = getattr(message, "usage_metadata", None)
        if usage:
            return usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        return 0, 0