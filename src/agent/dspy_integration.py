"""DSPy integration for AI Agent LangGraph system."""

import dspy
from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class DiagnosisResult(BaseModel):
    """Structured diagnosis result from DSPy."""
    diagnosis: str
    solution_steps: str
    severity: str
    confidence: float
    platform: str


class QuickFixSignature(dspy.Signature):
    """Generate quick fixes for common data platform issues."""
    error_type = dspy.InputField(desc="Type of error (connection, memory, timeout, etc.)")
    platform = dspy.InputField(desc="Platform (Airflow, Glue, Databricks)")
    quick_fix = dspy.OutputField(desc="One-line quick fix command or action")


class DetailedAnalysisSignature(dspy.Signature):
    """Perform detailed analysis of complex data platform issues."""
    error_log = dspy.InputField(desc="Full error log or message")
    context = dspy.InputField(desc="Additional context (job config, timing, etc.)")
    platform = dspy.InputField(desc="Platform (Airflow, Glue, Databricks)")
    root_cause = dspy.OutputField(desc="Detailed root cause analysis")
    solution_plan = dspy.OutputField(desc="Comprehensive solution plan")
    prevention = dspy.OutputField(desc="Prevention strategies")


class DSPyTroubleshooter:
    """DSPy-powered troubleshooter for the AI agent system."""
    
    def __init__(self, model_config: Optional[Dict[str, Any]] = None):
        """Initialize DSPy troubleshooter."""
        self.model_config = model_config or {}
        self._setup_dspy()
        
        # Initialize modules
        self.quick_fixer = dspy.Predict(QuickFixSignature)
        self.detailed_analyzer = dspy.ChainOfThought(DetailedAnalysisSignature)
        
        # Load optimized versions if available
        self._load_optimized_modules()
    
    def _setup_dspy(self):
        """Setup DSPy with appropriate LLM."""
        # Use the same LLM configuration as the main agent system
        if "openai" in self.model_config:
            lm = dspy.OpenAI(
                model=self.model_config.get("model", "gpt-4o-mini"),
                api_key=self.model_config.get("api_key"),
                temperature=self.model_config.get("temperature", 0.1)
            )
        elif "anthropic" in self.model_config:
            lm = dspy.Claude(
                model=self.model_config.get("model", "claude-3-sonnet-20240229"),
                api_key=self.model_config.get("api_key"),
                temperature=self.model_config.get("temperature", 0.1)
            )
        else:
            # Default to local model
            lm = dspy.OllamaLocal(
                model="llama3.2:3b",
                temperature=0.1
            )
        
        dspy.settings.configure(lm=lm)
    
    def _load_optimized_modules(self):
        """Load pre-optimized DSPy modules if available."""
        try:
            # Try to load compiled/optimized versions
            # These would be created by running optimization scripts
            pass
        except Exception:
            # Use default modules if no optimized versions available
            pass
    
    def quick_fix(self, error_type: str, platform: str) -> str:
        """Get quick fix for common issues."""
        result = self.quick_fixer(error_type=error_type, platform=platform)
        return result.quick_fix
    
    def detailed_analysis(self, error_log: str, context: str, platform: str) -> DiagnosisResult:
        """Perform detailed analysis of complex issues."""
        result = self.detailed_analyzer(
            error_log=error_log,
            context=context, 
            platform=platform
        )
        
        return DiagnosisResult(
            diagnosis=result.root_cause,
            solution_steps=result.solution_plan,
            severity="Medium",  # Could be enhanced with severity classification
            confidence=0.8,  # Could be enhanced with confidence scoring
            platform=platform
        )
    
    def optimize_with_feedback(self, training_examples: List[Dict[str, Any]]):
        """Optimize DSPy modules with user feedback."""
        # Convert feedback to DSPy examples
        trainset = []
        for example in training_examples:
            dspy_example = dspy.Example(**example).with_inputs(
                list(example.keys())[:-1]  # All keys except the last (output)
            )
            trainset.append(dspy_example)
        
        # Create optimizer
        optimizer = dspy.BootstrapFewShot(
            metric=self._troubleshooting_metric,
            max_bootstrapped_demos=5,
            max_labeled_demos=3
        )
        
        # Optimize modules
        self.detailed_analyzer = optimizer.compile(self.detailed_analyzer, trainset=trainset)
        
        return True
    
    def _troubleshooting_metric(self, example, pred, trace=None):
        """Custom metric for troubleshooting quality."""
        if not pred:
            return 0.0
        
        score = 0.0
        
        # Check if solution contains actionable steps
        if hasattr(pred, 'solution_plan'):
            solution = pred.solution_plan.lower()
            actionable_keywords = ['check', 'verify', 'restart', 'update', 'configure']
            score += sum(0.1 for keyword in actionable_keywords if keyword in solution)
        
        # Check if root cause is comprehensive
        if hasattr(pred, 'root_cause'):
            if len(pred.root_cause.split()) > 10:  # Detailed analysis
                score += 0.3
        
        # Check if prevention strategies are provided
        if hasattr(pred, 'prevention') and len(pred.prevention) > 20:
            score += 0.2
        
        return min(score, 1.0)


def create_dspy_troubleshooter(agent_config: Dict[str, Any]) -> DSPyTroubleshooter:
    """Factory function to create DSPy troubleshooter from agent config."""
    llm_config = agent_config.get("llm", {})
    return DSPyTroubleshooter(model_config=llm_config)


# Example usage with your agent system
def integrate_with_langgraph():
    """Example of how to integrate DSPy with your LangGraph agents."""
    
    class TroubleshootingAgent:
        def __init__(self, config: Dict[str, Any]):
            self.dspy_troubleshooter = create_dspy_troubleshooter(config)
        
        def diagnose_issue(self, error_log: str, platform: str, context: str = "") -> DiagnosisResult:
            """Diagnose issue using DSPy."""
            return self.dspy_troubleshooter.detailed_analysis(
                error_log=error_log,
                context=context,
                platform=platform
            )
        
        def get_quick_fix(self, error_type: str, platform: str) -> str:
            """Get quick fix using DSPy."""
            return self.dspy_troubleshooter.quick_fix(error_type, platform)
    
    return TroubleshootingAgent