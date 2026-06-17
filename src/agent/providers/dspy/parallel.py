"""DSPy Parallel Execution — run multiple modules/calls concurrently."""

import dspy


class ParallelRunner:
    """Runs multiple DSPy module calls in parallel."""

    def __init__(self, num_threads: int = 4, timeout: int = 120):
        self.executor = dspy.Parallel(num_threads=num_threads, timeout=timeout)

    def run(self, module: dspy.Module, inputs: list[dict]) -> list:
        """Run a module on multiple inputs in parallel.

        Args:
            module: DSPy module to call
            inputs: List of kwarg dicts, one per call

        Returns:
            List of Prediction results (ordered same as inputs)
        """
        exec_pairs = [(module, inp) for inp in inputs]
        return self.executor(exec_pairs)
