#!/usr/bin/env python3
"""DSPy Demo: Data Platform Troubleshooting Agent"""

import dspy
import os
from dotenv import load_dotenv

load_dotenv()

class ErrorDiagnosisSignature(dspy.Signature):
    """Diagnose data platform errors and provide structured solutions."""
    error_log = dspy.InputField(desc="Error message or log snippet")
    platform = dspy.InputField(desc="Platform: Airflow, AWS Glue, or Databricks") 
    diagnosis = dspy.OutputField(desc="Root cause analysis")
    solution_steps = dspy.OutputField(desc="Step-by-step solution")
    severity = dspy.OutputField(desc="Critical, High, Medium, Low")


class TroubleshootingAgent(dspy.Module):
    def __init__(self):
        super().__init__()
        self.diagnose = dspy.ChainOfThought(ErrorDiagnosisSignature)
        
    def forward(self, error_log: str, platform: str):
        return self.diagnose(error_log=error_log, platform=platform)


def setup_dspy():
    """Configure DSPy with available LLM."""
    # Use a simple dummy LM for demo purposes
    class DummyLM:
        def __init__(self):
            pass
            
        def __call__(self, prompt, **kwargs):
            # Simple mock responses based on platform
            if "airflow" in prompt.lower():
                return ["Task timeout issue detected. 1. Check DAG configuration 2. Increase timeout 3. Monitor resources. Severity: Medium"]
            elif "glue" in prompt.lower():
                return ["AWS Glue permissions issue. 1. Verify IAM roles 2. Check S3 access 3. Update job configuration. Severity: High"]
            elif "databricks" in prompt.lower():
                return ["Cluster resource issue. 1. Check cluster health 2. Scale resources 3. Restart if needed. Severity: High"]
            else:
                return ["Generic troubleshooting steps: 1. Check logs 2. Verify configuration 3. Restart service. Severity: Medium"]
    
    lm = DummyLM()
    dspy.settings.configure(lm=lm)
    return lm


def create_training_examples():
    """Create training examples for troubleshooting scenarios."""
    return [
        dspy.Example(
            error_log="airflow.exceptions.AirflowTaskTimeout: Task timed out after 3600 seconds",
            platform="Airflow",
            diagnosis="Task exceeded configured timeout limit due to long-running operation",
            solution_steps="1. Increase task timeout in DAG 2. Optimize query performance 3. Check resource allocation",
            severity="Medium"
        ).with_inputs("error_log", "platform"),
        
        dspy.Example(
            error_log="botocore.exceptions.NoCredentialsError: Unable to locate credentials",
            platform="AWS Glue",
            diagnosis="Missing or incorrect AWS credentials configuration",
            solution_steps="1. Check IAM role permissions 2. Verify AWS credentials 3. Update Glue job configuration",
            severity="High"
        ).with_inputs("error_log", "platform"),
        
        dspy.Example(
            error_log="com.databricks.WorkerDeadException: Worker node failed to respond",
            platform="Databricks",
            diagnosis="Worker node became unresponsive, likely due to resource exhaustion",
            solution_steps="1. Check cluster health 2. Monitor resource usage 3. Restart cluster if needed",
            severity="High"
        ).with_inputs("error_log", "platform")
    ]


def accuracy_metric(example, pred, trace=None):
    """Evaluate troubleshooting accuracy."""
    if not pred or not hasattr(pred, 'diagnosis'):
        return 0.0
    
    score = 0.0
    
    # Check if diagnosis contains relevant keywords
    diagnosis = pred.diagnosis.lower()
    error_log = example.error_log.lower()
    
    # Extract key terms from error message
    if "timeout" in error_log and "timeout" in diagnosis:
        score += 0.3
    if "credentials" in error_log and "credential" in diagnosis:
        score += 0.3
    if "worker" in error_log and "worker" in diagnosis:
        score += 0.3
        
    # Check if solution steps are actionable
    if hasattr(pred, 'solution_steps'):
        steps = pred.solution_steps.lower()
        actionable_words = ["check", "verify", "restart", "update", "configure", "increase"]
        action_score = sum(1 for word in actionable_words if word in steps)
        score += min(action_score * 0.1, 0.4)
    
    # Check severity classification
    if hasattr(pred, 'severity'):
        if pred.severity in ["Critical", "High", "Medium", "Low"]:
            score += 0.2
    
    return min(score, 1.0)


def demo_basic_usage():
    """Demo basic DSPy troubleshooting."""
    print("🔧 Basic DSPy Troubleshooting Demo")
    print("=" * 50)
    
    agent = TroubleshootingAgent()
    
    test_cases = [
        {
            "error_log": "Task instance failed: Connection refused (111)",
            "platform": "Airflow"
        },
        {
            "error_log": "java.lang.OutOfMemoryError: Java heap space",
            "platform": "AWS Glue" 
        },
        {
            "error_log": "Cluster terminated due to spot instance interruption",
            "platform": "Databricks"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n📋 Test Case {i}: {case['platform']}")
        print(f"Error: {case['error_log']}")
        
        result = agent(error_log=case['error_log'], platform=case['platform'])
        
        print(f"🔍 Diagnosis: {result.diagnosis}")
        print(f"⚡ Severity: {result.severity}")
        print(f"🛠️  Solution Steps: {result.solution_steps}")
        print("-" * 50)


def demo_optimization():
    """Demo DSPy optimization with training data."""
    print("\n🚀 DSPy Optimization Demo")
    print("=" * 50)
    
    # Create training data
    trainset = create_training_examples()
    
    # Create optimizer
    optimizer = dspy.BootstrapFewShot(
        metric=accuracy_metric,
        max_bootstrapped_demos=3,
        max_labeled_demos=2
    )
    
    # Compile optimized agent
    print("🔄 Optimizing agent with training data...")
    agent = TroubleshootingAgent()
    optimized_agent = optimizer.compile(agent, trainset=trainset)
    
    # Test optimized agent
    print("\n✨ Testing optimized agent:")
    result = optimized_agent(
        error_log="Connection pool exhausted for database connections",
        platform="Airflow"
    )
    
    print(f"🔍 Diagnosis: {result.diagnosis}")
    print(f"⚡ Severity: {result.severity}")  
    print(f"🛠️  Solution Steps: {result.solution_steps}")


def main():
    """Run DSPy troubleshooting demos."""
    print("🤖 DSPy Data Platform Troubleshooting Agent")
    print("=" * 60)
    
    try:
        # Setup DSPy
        lm = setup_dspy()
        print(f"✅ DSPy configured with LLM: {lm}")
        
        # Run demos
        demo_basic_usage()
        demo_optimization()
        
        print("\n🎉 DSPy demos completed successfully!")
        
    except Exception as e:
        print(f"❌ Error running demos: {e}")
        print("💡 Make sure you have OPENAI_API_KEY set or Ollama running")


if __name__ == "__main__":
    main()