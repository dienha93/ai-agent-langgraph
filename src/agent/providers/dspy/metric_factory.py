"""DSPy Metric Factory — built-in and custom metrics for evaluation."""

import importlib
from typing import Callable

import dspy


def exact_match(example, prediction, trace=None) -> float:
    """Returns 1.0 if prediction matches expected output exactly."""
    # Find the first output field to compare
    for key in example.keys():
        if key in example.inputs():
            continue
        expected = getattr(example, key, None)
        predicted = getattr(prediction, key, None)
        if expected is not None and predicted is not None:
            return 1.0 if str(predicted).strip() == str(expected).strip() else 0.0
    return 0.0


def answer_match(example, prediction, trace=None) -> float:
    """Returns 1.0 if prediction.answer matches example.answer (case-insensitive)."""
    expected = getattr(example, "answer", "")
    predicted = getattr(prediction, "answer", "")
    return 1.0 if predicted.strip().lower() == expected.strip().lower() else 0.0


def semantic_f1(example, prediction, trace=None) -> float:
    """Uses dspy's built-in SemanticF1 metric."""
    return dspy.evaluate.SemanticF1()(example, prediction, trace)


_BUILT_IN_METRICS = {
    "exact_match": exact_match,
    "answer_match": answer_match,
    "semantic_f1": semantic_f1,
}


class MetricFactory:
    """Creates metric functions from config strings."""

    @staticmethod
    def create(metric_name: str) -> Callable:
        """Get a metric function by name or dotted module path.

        Built-in: "exact_match", "answer_match", "semantic_f1"
        Custom: "mypackage.mymodule.my_metric_fn"
        """
        if metric_name in _BUILT_IN_METRICS:
            return _BUILT_IN_METRICS[metric_name]

        # Try loading as dotted path
        try:
            module_path, fn_name = metric_name.rsplit(".", 1)
            module = importlib.import_module(module_path)
            return getattr(module, fn_name)
        except (ValueError, ImportError, AttributeError) as e:
            supported = ", ".join(_BUILT_IN_METRICS.keys())
            raise ValueError(
                f"Unknown metric '{metric_name}'. Built-in: {supported}. "
                f"Or provide a dotted path like 'mymodule.my_fn'. Error: {e}"
            )
