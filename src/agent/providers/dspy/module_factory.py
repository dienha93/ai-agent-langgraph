"""DSPy Module Factory — creates DSPy modules from config."""

import dspy


# Registry of module types
_MODULE_MAP = {
    "predict": dspy.Predict,
    "chain_of_thought": dspy.ChainOfThought,
    "react": dspy.ReAct,
}


class ModuleFactory:
    """Creates DSPy modules from config-driven module type and signature."""

    @staticmethod
    def create(module_type: str, signature, **kwargs) -> dspy.Module:
        """Create a DSPy module by type.

        Args:
            module_type: One of "predict", "chain_of_thought", "react", etc.
            signature: A dspy.Signature class or string like "question -> answer"
            **kwargs: Extra args (tools for react, max_iters, etc.)
        """
        if module_type == "react":
            tools = kwargs.pop("tools", [])
            max_iters = kwargs.pop("max_iters", 5)
            return dspy.ReAct(signature, tools=tools, max_iters=max_iters, **kwargs)

        if module_type == "refine":
            # Refine wraps another module with iterative self-correction
            inner_type = kwargs.pop("inner_module", "chain_of_thought")
            n = kwargs.pop("N", 3)
            reward_fn = kwargs.pop("reward_fn", None)
            threshold = kwargs.pop("threshold", 0.8)
            inner = ModuleFactory.create(inner_type, signature)
            if reward_fn is None:
                reward_fn = lambda inputs, output: 1.0  # default: always accept
            return dspy.Refine(module=inner, N=n, reward_fn=reward_fn, threshold=threshold)

        if module_type == "best_of_n":
            inner_type = kwargs.pop("inner_module", "chain_of_thought")
            n = kwargs.pop("N", 3)
            reward_fn = kwargs.pop("reward_fn", None)
            threshold = kwargs.pop("threshold", 0.5)
            inner = ModuleFactory.create(inner_type, signature)
            if reward_fn is None:
                reward_fn = lambda inputs, output: 1.0
            return dspy.BestOfN(module=inner, N=n, reward_fn=reward_fn, threshold=threshold)

        if module_type == "ensemble":
            # Create multiple inner modules of different types and ensemble them
            inner_types = kwargs.pop("inner_modules", ["predict", "chain_of_thought"])
            reduce_fn = kwargs.pop("reduce_fn", None)
            modules = [ModuleFactory.create(t, signature) for t in inner_types]
            # Ensemble is an optimizer that combines programs — wrap as compiled
            ensemble_optimizer = dspy.Ensemble(reduce_fn=reduce_fn, size=len(modules))
            return ensemble_optimizer.compile(modules)

        cls = _MODULE_MAP.get(module_type)
        if not cls:
            supported = ", ".join(_MODULE_MAP.keys())
            raise ValueError(f"Unknown DSPy module type '{module_type}'. Supported: {supported}")
        return cls(signature, **kwargs)
