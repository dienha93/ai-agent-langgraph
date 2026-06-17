"""Unit tests for DSPy providers — Sprint 6: BestOfN, Parallel, MCP."""

import pytest
import dspy

from agent.providers.dspy.module_factory import ModuleFactory
from agent.providers.dspy.parallel import ParallelRunner
from agent.providers.dspy.mcp_adapter import MCPToolAdapter
from agent.providers.dspy.lm_adapter import get_dspy_lm


@pytest.fixture(autouse=True)
def configure_dspy():
    dspy.configure(lm=get_dspy_lm())


class TestBestOfN:

    def test_create_best_of_n(self):
        m = ModuleFactory.create("best_of_n", "question -> answer", N=3, threshold=0.5)
        assert isinstance(m, dspy.BestOfN)

    def test_best_of_n_default_inner_cot(self):
        m = ModuleFactory.create("best_of_n", "question -> answer")
        assert isinstance(m, dspy.BestOfN)

    def test_best_of_n_custom_inner(self):
        m = ModuleFactory.create("best_of_n", "question -> answer", inner_module="predict", N=5)
        assert isinstance(m, dspy.BestOfN)

    def test_best_of_n_with_reward_fn(self):
        def my_reward(inputs, output):
            return 1.0 if hasattr(output, "answer") else 0.0
        m = ModuleFactory.create("best_of_n", "question -> answer", reward_fn=my_reward, N=2, threshold=0.5)
        assert isinstance(m, dspy.BestOfN)


class TestParallelRunner:

    def test_init(self):
        runner = ParallelRunner(num_threads=2)
        assert runner.executor is not None

    def test_init_custom_timeout(self):
        runner = ParallelRunner(num_threads=4, timeout=60)
        assert runner.executor is not None


class TestMCPToolAdapter:

    def test_from_mcp_manager_with_invalid_server(self):
        """MCP adapter returns empty list when server connection fails."""
        from agent.extensions.mcp import MCPManager
        mcp = MCPManager({})
        tools = MCPToolAdapter.from_mcp_manager(mcp, ["nonexistent"])
        assert tools == []


class TestModuleFactoryAll:
    """Verify all module types are accessible."""

    @pytest.mark.parametrize("module_type", [
        "predict", "chain_of_thought", "react", "refine", "best_of_n"
    ])
    def test_all_module_types_create(self, module_type):
        kwargs = {}
        if module_type == "react":
            kwargs["tools"] = []
        m = ModuleFactory.create(module_type, "question -> answer", **kwargs)
        assert m is not None
