#!/usr/bin/env python3
"""Real DSPy Test for AI Agent LangGraph Project"""

import dspy
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class PlatformDiagnosisSignature(dspy.Signature):
    """Diagnose data platform issues and provide structured solutions."""
    error_message = dspy.InputField(desc="Error message or exception")
    platform = dspy.InputField(desc="Data platform: Airflow, AWS Glue, or Databricks")
    context = dspy.InputField(desc="Additional context about the issue", optional=True)
    
    diagnosis = dspy.OutputField(desc="Root cause analysis of the issue")
    solution = dspy.OutputField(desc="Step-by-step solution")
    severity = dspy.OutputField(desc="Issue severity: Critical, High, Medium, Low")


class TroubleshootingModule(dspy.Module):
    """DSPy module for data platform troubleshooting."""
    
    def __init__(self):
        super().__init__()
        self.diagnose = dspy.ChainOfThought(PlatformDiagnosisSignature)
    
    def forward(self, error_message, platform, context=""):
        return self.diagnose(
            error_message=error_message,
            platform=platform,
            context=context
        )


def setup_dspy_with_real_llm():
    """Setup DSPy with real LLM from your project config."""
    
    # Try OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        print("🔧 Configuring DSPy with OpenAI...")
        lm = dspy.LM('openai/gpt-4o-mini', api_key=api_key)
        dspy.configure(lm=lm)
        return lm
    
    # Try Anthropic
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        print("🔧 Configuring DSPy with Anthropic...")
        lm = dspy.LM('anthropic/claude-3-haiku-20240307', api_key=anthropic_key)
        dspy.configure(lm=lm)
        return lm
    
    # Try local Ollama
    try:
        print("🔧 Trying local Ollama...")
        lm = dspy.LM('ollama/llama3.2:3b')
        # Test connection
        lm("Hello")
        dspy.configure(lm=lm)
        return lm
    except Exception as e:
        print(f"❌ Ollama not available: {e}")
    
    raise Exception("No LLM provider available. Please set OPENAI_API_KEY, ANTHROPIC_API_KEY, or start Ollama.")


def create_training_examples():
    """Create training examples based on your data platform context."""
    return [
        dspy.Example(
            error_message="airflow.exceptions.AirflowTaskTimeout: Task timed out after 3600 seconds",
            platform="Airflow",
            context="DAG with heavy ETL processing, peak hours",
            diagnosis="Task execution exceeded configured timeout due to resource constraints during peak processing",
            solution="1. Increase task timeout in DAG definition 2. Optimize SQL queries 3. Consider task parallelization 4. Monitor resource usage patterns",
            severity="Medium"
        ).with_inputs("error_message", "platform", "context"),
        
        dspy.Example(
            error_message="botocore.exceptions.NoCredentialsError: Unable to locate credentials",
            platform="AWS Glue",
            context="New job deployment, IAM role recently modified",
            diagnosis="AWS credentials not properly configured for Glue job execution role",
            solution="1. Verify IAM role has correct policies 2. Check Glue job role configuration 3. Validate S3 bucket permissions 4. Test credentials manually",
            severity="High"
        ).with_inputs("error_message", "platform", "context"),
        
        dspy.Example(
            error_message="com.databricks.WorkerDeadException: Worker node became unresponsive",
            platform="Databricks",
            context="Large dataset processing, spot instances enabled",
            diagnosis="Worker node failure likely due to spot instance termination or resource exhaustion",
            solution="1. Check cluster event logs 2. Consider on-demand instances 3. Implement checkpointing 4. Reduce data partition size",
            severity="High"
        ).with_inputs("error_message", "platform", "context"),
    ]


def troubleshooting_accuracy_metric(example, pred, trace=None):
    """Custom metric to evaluate troubleshooting quality."""
    if not pred or not all(hasattr(pred, attr) for attr in ['diagnosis', 'solution', 'severity']):
        return 0.0
    
    score = 0.0
    
    # Check diagnosis quality (30%)
    diagnosis_keywords = ['timeout', 'credentials', 'worker', 'resource', 'configuration', 'permission']
    error_lower = example.error_message.lower()
    pred_diagnosis = pred.diagnosis.lower()
    
    relevant_keywords = [kw for kw in diagnosis_keywords if kw in error_lower]
    diagnosis_score = sum(1 for kw in relevant_keywords if kw in pred_diagnosis)
    if relevant_keywords:
        score += 0.3 * (diagnosis_score / len(relevant_keywords))
    
    # Check solution actionability (40%)
    actionable_words = ['check', 'verify', 'increase', 'optimize', 'configure', 'restart', 'monitor']
    solution_score = sum(1 for word in actionable_words if word in pred.solution.lower())
    score += 0.4 * min(solution_score / 4, 1.0)  # Normalize to max 4 actions
    
    # Check severity appropriateness (20%)
    if pred.severity in ['Critical', 'High', 'Medium', 'Low']:
        score += 0.2
    
    # Bonus for completeness (10%)
    if len(pred.solution.split()) > 15:  # Detailed solution
        score += 0.1
    
    return min(score, 1.0)


def test_dspy_real():
    """Test DSPy with real LLM and your project context."""
    print("🤖 Testing DSPy in AI Agent LangGraph Project")
    print("=" * 60)
    
    try:
        # Setup LLM
        lm = setup_dspy_with_real_llm()
        print(f"✅ Successfully configured: {type(lm).__name__}")
        
        # Create troubleshooting module
        troubleshooter = TroubleshootingModule()
        
        # Test basic functionality
        print("\n🔧 Testing Basic Troubleshooting...")
        test_cases = [
            {
                "error_message": "Connection timeout to PostgreSQL database",
                "platform": "Airflow",
                "context": "Production environment, network changes this week"
            },
            {
                "error_message": "S3 access denied error in ETL job",
                "platform": "AWS Glue",
                "context": "New data bucket, different AWS account"
            }
        ]
        
        for i, case in enumerate(test_cases, 1):
            print(f"\n📋 Test Case {i}:")
            print(f"Platform: {case['platform']}")
            print(f"Error: {case['error_message']}")
            print(f"Context: {case['context']}")
            
            result = troubleshooter(
                error_message=case['error_message'],
                platform=case['platform'],
                context=case['context']
            )
            
            print(f"\n🔍 Diagnosis: {result.diagnosis}")
            print(f"🛠️  Solution: {result.solution}")
            print(f"⚡ Severity: {result.severity}")
            print("-" * 50)
        
        # Test optimization
        print("\n🚀 Testing DSPy Optimization...")
        trainset = create_training_examples()
        
        # Create optimizer
        optimizer = dspy.BootstrapFewShot(
            metric=troubleshooting_accuracy_metric,
            max_bootstrapped_demos=3,
            max_labeled_demos=2
        )
        
        # Optimize the troubleshooter
        print("🔄 Compiling optimized troubleshooter...")
        optimized_troubleshooter = optimizer.compile(
            troubleshooter,
            trainset=trainset
        )
        
        # Test optimized version
        print("\n✨ Testing Optimized Version:")
        result = optimized_troubleshooter(
            error_message="Spark driver out of memory error",
            platform="Databricks",
            context="Large dataset join operation, 10GB+ data"
        )
        
        print(f"🔍 Optimized Diagnosis: {result.diagnosis}")
        print(f"🛠️  Optimized Solution: {result.solution}")
        print(f"⚡ Optimized Severity: {result.severity}")
        
        # Save optimized model (optional)
        compiled_path = Path("compiled/dspy_troubleshooter.json")
        compiled_path.parent.mkdir(exist_ok=True)
        print(f"\n💾 Optimized model can be saved to: {compiled_path}")
        
        print("\n🎉 DSPy Real Test Completed Successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error during DSPy test: {e}")
        print("\n💡 Troubleshooting tips:")
        print("1. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env")
        print("2. Or start Ollama locally: ollama serve")
        print("3. Check your internet connection")
        return False


def integration_guide():
    """Show how to integrate DSPy with your current system."""
    print("\n" + "="*60)
    print("🔗 DSPy Integration Guide for Your Project")
    print("="*60)
    
    print("""
1. 📁 FILE STRUCTURE:
   src/agent/dspy_integration.py  ✅ (Created)
   tests/test_dspy_integration.py ✅ (Created)
   
2. 🔧 INTEGRATION POINTS:
   - Replace manual prompt engineering in agents
   - Add DSPy modules to your LangGraph nodes
   - Use DSPy teleprompters for optimization
   
3. 📊 TRAINING DATA:
   - Collect troubleshooting examples from your use_cases/
   - Create examples from your knowledge base
   - Use mem0ai stored successful resolutions
   
4. 🎯 OPTIMIZATION WORKFLOW:
   - Create DSPy signatures for each agent task
   - Train with BootstrapFewShot teleprompter
   - Evaluate with custom metrics
   - Save optimized modules to compiled/
   
5. 🚀 DEPLOYMENT:
   - Load optimized DSPy modules in production
   - Monitor performance metrics
   - Continuously retrain with new examples
    """)


if __name__ == "__main__":
    success = test_dspy_real()
    if success:
        integration_guide()