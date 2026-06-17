"""Unit tests for DSPy providers — Sprint 5: Advanced Optimizers."""

import pytest
import dspy

from agent.providers.dspy.optimizer_factory import OptimizerFactory
from agent.providers.dspy.metric_factory import exact_match
from agent.providers.dspy.lm_adapter import get_dspy_lm


@pytest.fixture(autouse=True)
def configure_dspy():
    """Ensure dspy is configured for all tests in this module."""
    dspy.configure(lm=get_dspy_lm())


class TestGEPA:

    def test_create_gepa(self):
        gepa = OptimizerFactory.create("gepa", metric=exact_match, auto="light")
        assert isinstance(gepa, dspy.GEPA)

    def test_gepa_auto_presets(self):
        for preset in ("light", "medium", "heavy"):
            gepa = OptimizerFactory.create("gepa", metric=exact_match, auto=preset)
            assert isinstance(gepa, dspy.GEPA)


class TestMIPROv2:

    def test_create_mipro(self):
        mipro = OptimizerFactory.create("mipro_v2", metric=exact_match, auto="light")
        assert isinstance(mipro, dspy.MIPROv2)

    def test_mipro_with_params(self):
        mipro = OptimizerFactory.create(
            "mipro_v2", metric=exact_match, auto="medium",
            max_bootstrapped_demos=2, max_labeled_demos=2,
        )
        assert isinstance(mipro, dspy.MIPROv2)


class TestKNNFewShot:

    def _examples(self):
        return [
            dspy.Example(question="Q1", answer="A1").with_inputs("question"),
            dspy.Example(question="Q2", answer="A2").with_inputs("question"),
            dspy.Example(question="Q3", answer="A3").with_inputs("question"),
        ]

    def test_create_knn(self):
        knn = OptimizerFactory.create("knn_few_shot", k=2, trainset=self._examples())
        assert isinstance(knn, dspy.KNNFewShot)

    def test_knn_default_vectorizer(self):
        """KNN creates with default embedding model if none provided."""
        knn = OptimizerFactory.create("knn_few_shot", k=1, trainset=self._examples())
        assert isinstance(knn, dspy.KNNFewShot)

    def test_knn_empty_trainset(self):
        """KNN with empty trainset still creates (may fail at compile time)."""
        knn = OptimizerFactory.create("knn_few_shot", k=1, trainset=[])
        assert isinstance(knn, dspy.KNNFewShot)


class TestOptimizerFactoryEdgeCases:

    def test_invalid_optimizer_raises(self):
        with pytest.raises(ValueError, match="Unknown optimizer"):
            OptimizerFactory.create("nonexistent")

    def test_all_supported_listed_in_error(self):
        try:
            OptimizerFactory.create("bad")
        except ValueError as e:
            assert "gepa" in str(e)
            assert "mipro_v2" in str(e)
            assert "knn_few_shot" in str(e)
