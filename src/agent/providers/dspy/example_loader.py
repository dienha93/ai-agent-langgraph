"""DSPy Example Loader — loads training/eval data from JSONL files."""

import json
import logging
from pathlib import Path

import dspy

logger = logging.getLogger(__name__)


class ExampleLoader:
    """Loads dspy.Example objects from JSONL files."""

    @staticmethod
    def load(path: str, input_keys: list[str] | None = None) -> list[dspy.Example]:
        """Load examples from a JSONL file.

        Each line is a JSON object whose keys become Example fields.
        If input_keys is provided, those fields are marked as inputs.

        Args:
            path: Path to .jsonl file
            input_keys: Field names to mark as inputs (rest are outputs)

        Returns:
            List of dspy.Example objects. Empty list if file missing.
        """
        file = Path(path)
        if not file.exists():
            logger.warning(f"Examples file not found: {path}")
            return []

        examples = []
        for line in file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                ex = dspy.Example(**data)
                if input_keys:
                    ex = ex.with_inputs(*input_keys)
                examples.append(ex)
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"Skipping invalid example line: {e}")

        return examples
