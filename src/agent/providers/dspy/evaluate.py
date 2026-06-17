"""DSPy Evaluate — run evaluation against a dataset."""

import json
from datetime import datetime
from pathlib import Path

import dspy

from agent.providers.dspy.example_loader import ExampleLoader
from agent.providers.dspy.metric_factory import MetricFactory
from agent.providers.dspy.module_factory import ModuleFactory
from agent.providers.dspy.signature_factory import SignatureFactory


def run_evaluate(
    module_type: str,
    signature: str,
    dataset_path: str,
    metric_name: str = "exact_match",
    input_keys: list[str] | None = None,
    num_threads: int = 1,
    output_dir: str = "docs/metrics",
) -> dict:
    """Run dspy.Evaluate on a module against a dataset.

    Returns dict with {score, num_examples, results}.
    """
    # Load examples
    examples = ExampleLoader.load(dataset_path, input_keys=input_keys)
    if not examples:
        return {"score": 0, "num_examples": 0, "error": f"No examples in {dataset_path}"}

    # Create module and metric
    module = ModuleFactory.create(module_type, signature)
    metric = MetricFactory.create(metric_name)

    # Run evaluation
    evaluator = dspy.Evaluate(
        devset=examples,
        metric=metric,
        num_threads=num_threads,
        display_progress=True,
    )
    eval_result = evaluator(module)
    score = eval_result.score / 100.0  # EvaluationResult.score is 0-100
    results = eval_result.results

    # Save results
    output = {
        "score": score,
        "num_examples": len(examples),
        "metric": metric_name,
        "module": module_type,
        "signature": signature,
        "dataset": dataset_path,
        "timestamp": datetime.now().isoformat(),
    }

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(output_dir) / f"{module_type}-eval-{ts}.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))

    print(f"\n{'─' * 40}")
    print(f"  Score: {float(score):.2%}")
    print(f"  Examples: {len(examples)}")
    print(f"  Metric: {metric_name}")
    print(f"  Saved: {out_path}")
    print(f"{'─' * 40}\n")

    return output
