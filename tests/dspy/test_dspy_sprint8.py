"""Unit tests for DSPy providers — Sprint 8: Ensemble, InferRules, Validation, Public API."""

import pytest
import dspy

from agent.providers.dspy.lm_adapter import get_dspy_lm
from agent.providers.dspy.module_factory import ModuleFactory
from agent.providers.dspy.optimizer_factory import OptimizerFactory
from agent.providers.dspy.metric_factory import exact_match


@pytest.fixture(autouse=True)
def configure_dspy():
    dspy.configure(lm=get_dspy_lm())


class TestEnsemble:

    def test_create_ensemble_default(self):
        m = ModuleFactory.create("ensemble", "question -> answer")
        # Ensemble.compile returns a Module
        assert m is not None

    def test_create_ensemble_custom_inner(self):
        m = ModuleFactory.create("ensemble", "question -> answer", inner_modules=["predict", "chain_of_thought", "predict"])
        assert m is not None


class TestInferRules:

    def test_create_infer_rules(self):
        opt = OptimizerFactory.create("infer_rules", num_candidates=5, num_rules=5)
        assert isinstance(opt, dspy.InferRules)

    def test_create_infer_rules_default(self):
        opt = OptimizerFactory.create("infer_rules")
        assert isinstance(opt, dspy.InferRules)


class TestConfigValidation:

    def test_invalid_module_raises(self):
        from agent.config import DspyAgentConfig
        with pytest.raises(ValueError, match="Invalid dspy module"):
            DspyAgentConfig(module="invalid_module", signature="q -> a")

    def test_missing_signature_raises(self):
        from agent.config import DspyAgentConfig
        with pytest.raises(ValueError, match="signature is required"):
            DspyAgentConfig(enabled=True, module="predict", signature="")

    def test_invalid_signature_format_raises(self):
        from agent.config import DspyAgentConfig
        with pytest.raises(ValueError, match="Expected 'inputs -> outputs'"):
            DspyAgentConfig(module="predict", signature="no_arrow_here")

    def test_valid_config_passes(self):
        from agent.config import DspyAgentConfig
        cfg = DspyAgentConfig(module="chain_of_thought", signature="question -> answer")
        assert cfg.module == "chain_of_thought"

    def test_disabled_skips_signature_check(self):
        from agent.config import DspyAgentConfig
        cfg = DspyAgentConfig(enabled=False, module="predict", signature="")
        assert cfg.enabled is False


class TestPublicAPI:

    def test_all_imports_from_package(self):
        from agent.providers.dspy import (
            get_dspy_lm, ModuleFactory, SignatureFactory,
            OptimizerFactory, MetricFactory, ExampleLoader,
            AdapterFactory, DSPyToolAdapter, MCPToolAdapter,
            ParallelRunner, run_evaluate, run_optimize,
        )
        assert callable(get_dspy_lm)
        assert callable(ModuleFactory.create)
        assert callable(run_evaluate)
        assert callable(run_optimize)
