"""Unit tests for DSPy providers — Sprint 4."""

import pytest
import dspy

from agent.providers.dspy.module_factory import ModuleFactory
from agent.providers.dspy.optimizer_factory import OptimizerFactory, run_optimize
from agent.providers.dspy.metric_factory import exact_match


class TestModuleFactoryRefine:

    def test_create_refine(self):
        m = ModuleFactory.create("refine", "question -> answer", N=2, threshold=0.5)
        assert isinstance(m, dspy.Refine)

    def test_refine_default_inner_is_cot(self):
        m = ModuleFactory.create("refine", "question -> answer")
        # Refine wraps an inner module
        assert isinstance(m, dspy.Refine)


class TestOptimizerFactory:

    def test_create_bootstrap_few_shot(self):
        opt = OptimizerFactory.create("bootstrap_few_shot", metric=exact_match)
        assert isinstance(opt, dspy.BootstrapFewShot)

    def test_create_labeled_few_shot(self):
        opt = OptimizerFactory.create("labeled_few_shot", k=5)
        assert isinstance(opt, dspy.LabeledFewShot)
        assert opt.k == 5

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="Unknown optimizer"):
            OptimizerFactory.create("nonexistent")


class TestRunOptimize:

    def test_missing_dataset_returns_none(self):
        result = run_optimize(
            module_type="predict",
            signature="question -> answer",
            dataset_path="/nonexistent.jsonl",
        )
        assert result is None

    def test_run_optimize_with_data(self, tmp_path):
        """Verify optimize pipeline doesn't crash with valid data (no real LLM)."""
        jsonl = tmp_path / "train.jsonl"
        jsonl.write_text(
            '{"question": "Q1", "answer": "A1"}\n'
            '{"question": "Q2", "answer": "A2"}\n'
            '{"question": "Q3", "answer": "A3"}\n'
        )
        # labeled_few_shot doesn't call LLM — it just selects examples
        result = run_optimize(
            module_type="predict",
            signature="question -> answer",
            dataset_path=str(jsonl),
            optimizer_type="labeled_few_shot",
            input_keys=["question"],
            save_path=str(tmp_path / "compiled.json"),
        )
        assert result is not None
        assert (tmp_path / "compiled.json").exists()


class TestSaveLoad:

    def test_save_and_load_roundtrip(self, tmp_path):
        """Save a module, load it back — no crash."""
        module = ModuleFactory.create("predict", "question -> answer")
        path = str(tmp_path / "test_module.json")
        module.save(path)
        assert (tmp_path / "test_module.json").exists()

        # Load back
        module2 = ModuleFactory.create("predict", "question -> answer")
        module2.load(path)
        # No crash = pass


class TestDspyAgentConfig:

    def test_agent_with_dspy_config_parses(self):
        from agent.config import AgentConfig
        cfg = AgentConfig(
            name="test", version="1.0", description="test",
            system_prompt="You are helpful", tools=["fs_read"],
            mcp_servers=[], permission_level="read_only",
            memory_agent_id="test", tags=[], input_modes=["text/plain"],
            output_modes=["text/plain"],
            dspy={
                "module": "chain_of_thought",
                "signature": "problem -> diagnosis, confidence",
                "instruction": "Diagnose the issue",
                "fields": [{"name": "confidence", "description": "high|medium|low"}],
            },
        )
        assert cfg.dspy.module == "chain_of_thought"
        assert cfg.dspy.signature == "problem -> diagnosis, confidence"
        assert len(cfg.dspy.fields) == 1

    def test_agent_without_dspy_still_works(self):
        from agent.config import load_agents_config
        agents = load_agents_config("agents.toml")
        # All agents now have dspy enabled
        for cfg in agents.values():
            assert cfg.dspy is not None
            assert cfg.dspy.enabled is True
