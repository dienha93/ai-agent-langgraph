"""DSPy Optimizer Factory — creates optimizers from config."""

import dspy

from agent.providers.dspy.example_loader import ExampleLoader
from agent.providers.dspy.metric_factory import MetricFactory
from agent.providers.dspy.module_factory import ModuleFactory


class OptimizerFactory:
    """Creates DSPy optimizers from config-driven optimizer type."""

    @staticmethod
    def create(optimizer_type: str, **kwargs):
        """Create a DSPy optimizer by type."""
        if optimizer_type == "labeled_few_shot":
            return dspy.LabeledFewShot(k=kwargs.get("k", 3))

        if optimizer_type == "bootstrap_few_shot":
            return dspy.BootstrapFewShot(
                max_bootstrapped_demos=kwargs.get("max_bootstrapped_demos", 4),
                max_labeled_demos=kwargs.get("max_labeled_demos", 4),
                metric=kwargs.get("metric"),
            )

        if optimizer_type == "gepa":
            metric = kwargs.get("metric")
            # GEPA requires 5-arg metric: (gold, pred, trace, pred_name, pred_trace)
            def gepa_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
                return metric(gold, pred, trace)
            return dspy.GEPA(
                metric=gepa_metric,
                auto=kwargs.get("auto", "light"),
                num_threads=kwargs.get("num_threads"),
                reflection_lm=kwargs.get("reflection_lm") or dspy.settings.lm,
            )

        if optimizer_type == "mipro_v2":
            return dspy.MIPROv2(
                metric=kwargs.get("metric"),
                auto=kwargs.get("auto", "light"),
                num_threads=kwargs.get("num_threads"),
                max_bootstrapped_demos=kwargs.get("max_bootstrapped_demos", 4),
                max_labeled_demos=kwargs.get("max_labeled_demos", 4),
            )

        if optimizer_type == "knn_few_shot":
            trainset = kwargs.get("trainset", [])
            k = kwargs.get("k", 3)
            vectorizer = kwargs.get("vectorizer")
            if vectorizer is None:
                vectorizer = dspy.Embedder("openai/text-embedding-3-small")
            return dspy.KNNFewShot(k=k, trainset=trainset, vectorizer=vectorizer)

        if optimizer_type == "bootstrap_finetune":
            return dspy.BootstrapFinetune(
                metric=kwargs.get("metric"),
                multitask=kwargs.get("multitask", True),
                num_threads=kwargs.get("num_threads"),
            )

        if optimizer_type == "better_together":
            metric = kwargs.get("metric")
            # BetterTogether takes named optimizer instances
            prompt_optimizer = kwargs.get("prompt_optimizer") or dspy.BootstrapFewShot(metric=metric)
            weight_optimizer = kwargs.get("weight_optimizer") or dspy.BootstrapFinetune(metric=metric)
            return dspy.BetterTogether(
                metric=metric,
                prompt_optimizer=prompt_optimizer,
                weight_optimizer=weight_optimizer,
            )

        if optimizer_type == "infer_rules":
            return dspy.InferRules(
                num_candidates=kwargs.get("num_candidates", 10),
                num_rules=kwargs.get("num_rules", 10),
                num_threads=kwargs.get("num_threads"),
            )

        supported = "labeled_few_shot, bootstrap_few_shot, gepa, mipro_v2, knn_few_shot, bootstrap_finetune, better_together, infer_rules"
        raise ValueError(f"Unknown optimizer '{optimizer_type}'. Supported: {supported}")

    @staticmethod
    def compile(optimizer, module, trainset: list) -> dspy.Module:
        """Run optimization and return compiled module."""
        return optimizer.compile(module, trainset=trainset)


def run_optimize(
    module_type: str,
    signature: str,
    dataset_path: str,
    optimizer_type: str = "bootstrap_few_shot",
    metric_name: str = "answer_match",
    input_keys: list[str] | None = None,
    save_path: str = "",
    max_cost_usd: float = 0,
    **kwargs,
) -> dspy.Module:
    """Run optimization pipeline: load data → create module → optimize → save.
    
    Args:
        max_cost_usd: If > 0, estimate cost before finetune and abort if exceeded.
    """
    examples = ExampleLoader.load(dataset_path, input_keys=input_keys)
    if not examples:
        print(f"❌ No examples found in {dataset_path}")
        return None

    # Cost guard for finetune optimizers
    if max_cost_usd > 0 and optimizer_type in ("bootstrap_finetune", "better_together"):
        estimated_cost = len(examples) * 0.008  # ~$0.008 per training example (rough estimate)
        if estimated_cost > max_cost_usd:
            print(f"❌ Estimated cost ${estimated_cost:.2f} exceeds limit ${max_cost_usd:.2f}. Aborting.")
            raise ValueError(f"Cost guard: estimated ${estimated_cost:.2f} > limit ${max_cost_usd:.2f}")

    module = ModuleFactory.create(module_type, signature)
    metric = MetricFactory.create(metric_name)

    optimizer = OptimizerFactory.create(optimizer_type, metric=metric, trainset=examples, **kwargs)
    compiled = OptimizerFactory.compile(optimizer, module, trainset=examples)

    # Save compiled program
    if not save_path:
        save_path = f"compiled/{module_type}_optimized.json"

    from pathlib import Path
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    compiled.save(save_path)

    print(f"\n{'─' * 40}")
    print(f"  ✅ Optimization complete")
    print(f"  Optimizer: {optimizer_type}")
    print(f"  Examples: {len(examples)}")
    print(f"  Saved: {save_path}")
    print(f"{'─' * 40}\n")

    return compiled
