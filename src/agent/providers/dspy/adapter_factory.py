"""DSPy Adapter Factory — selects prompt format adapter from config."""

import dspy

_ADAPTER_MAP = {
    "chat": dspy.ChatAdapter,
    "json": dspy.JSONAdapter,
    "xml": dspy.XMLAdapter,
}


class AdapterFactory:
    """Creates DSPy adapters from config string."""

    @staticmethod
    def create(adapter_type: str) -> dspy.Adapter:
        """Create a DSPy adapter by type.

        Args:
            adapter_type: One of "chat", "json", "xml"
        """
        cls = _ADAPTER_MAP.get(adapter_type)
        if not cls:
            supported = ", ".join(_ADAPTER_MAP.keys())
            raise ValueError(f"Unknown adapter '{adapter_type}'. Supported: {supported}")
        return cls()
