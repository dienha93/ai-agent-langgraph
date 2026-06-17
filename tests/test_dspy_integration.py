"""Test DSPy integration for troubleshooting scenarios."""

import dspy
import pytest
from typing import List, Dict, Any


class TroubleshootSignature(dspy.Signature):
    """Analyze data platform errors and suggest solutions."""
    error_message = dspy.InputField(desc="Error message or log")
    platform = dspy.InputField(desc="Platform (Airflow, Glue, Databricks)")
    solution = dspy.OutputField(desc="Troubleshooting steps")
    confidence = dspy.OutputField(desc="Confidence level (1-10)")


class DataPlatformTroubleshooter(dspy.Module):
    def __init__(self):
        super().__init__()
        self.diagnose = dspy.ChainOfThought(TroubleshootSignature)
    
    def forward(self, error_message: str, platform: str):
        return self.diagnose(error_message=error_message, platform=platform)


def test_basic_dspy():
    """Test basic DSPy functionality."""
    # Configure with a mock LM for testing
    lm = dspy.OpenAI(model="gpt-3.5-turbo", api_key="test-key", temperature=0.1)
    dspy.settings.configure(lm=lm)
    
    troubleshooter = DataPlatformTroubleshooter()
    
    # Test with sample error
    result = troubleshooter(
        error_message="Task failed with exit code 1",
        platform="Airflow"
    )
    
    assert hasattr(result, 'solution')
    assert hasattr(result, 'confidence')


def troubleshooting_metric(example, pred, trace=None):
    """Custom metric for troubleshooting quality."""
    if not pred or not hasattr(pred, 'solution'):
        return 0.0
    
    # Check if solution contains actionable steps
    solution = pred.solution.lower()
    actionable_words = ['check', 'verify', 'restart', 'update', 'configure', 'fix']
    
    score = sum(1 for word in actionable_words if word in solution) / len(actionable_words)
    
    # Bonus for confidence scoring
    try:
        confidence = int(pred.confidence)
        if 1 <= confidence <= 10:
            score += 0.1
    except:
        pass
    
    return min(score, 1.0)


@pytest.fixture
def sample_training_data():
    """Sample training data for troubleshooting scenarios."""
    return [
        dspy.Example(
            error_message="Task failed with exit code 1", 
            platform="Airflow",
            solution="1. Check task logs 2. Verify resource allocation 3. Restart task",
            confidence="8"
        ).with_inputs("error_message", "platform"),
        
        dspy.Example(
            error_message="Job failed: S3 access denied",
            platform="Glue", 
            solution="1. Check IAM permissions 2. Verify S3 bucket policy 3. Update role",
            confidence="9"
        ).with_inputs("error_message", "platform"),
        
        dspy.Example(
            error_message="Cluster startup timeout",
            platform="Databricks",
            solution="1. Check cluster configuration 2. Verify instance availability 3. Reduce cluster size",
            confidence="7"
        ).with_inputs("error_message", "platform")
    ]


def test_dspy_optimization(sample_training_data):
    """Test DSPy optimization with bootstrap few-shot."""
    lm = dspy.OpenAI(model="gpt-3.5-turbo", api_key="test-key", temperature=0.1)
    dspy.settings.configure(lm=lm)
    
    # Create optimizer
    optimizer = dspy.BootstrapFewShot(
        metric=troubleshooting_metric,
        max_bootstrapped_demos=3,
        max_labeled_demos=2
    )
    
    # Compile the program
    program = DataPlatformTroubleshooter()
    compiled_program = optimizer.compile(program, trainset=sample_training_data)
    
    # Test compiled program
    result = compiled_program(
        error_message="Connection timeout to database",
        platform="Airflow"  
    )
    
    assert hasattr(result, 'solution')
    assert len(result.solution) > 10  # Should have substantial solution