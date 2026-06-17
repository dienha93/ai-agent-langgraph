"""DSPy providers — prompt optimization and declarative LLM programming.

Public API:
    get_dspy_lm()              — Create dspy.LM from platform config
    ModuleFactory.create()     — Build modules: predict, chain_of_thought, react, refine, best_of_n, ensemble
    SignatureFactory            — Build signatures from config strings or dicts
    OptimizerFactory.create()  — Build optimizers: labeled_few_shot, bootstrap, gepa, mipro_v2, knn, finetune, better_together, infer_rules
    MetricFactory.create()     — Built-in or custom metrics
    ExampleLoader.load()       — Load JSONL → dspy.Example list
    AdapterFactory.create()    — chat, json, xml adapters
    DSPyToolAdapter            — LangChain tools → dspy.Tool
    MCPToolAdapter             — MCP servers → dspy.Tool
    ParallelRunner             — Run modules in parallel
    run_evaluate()             — Evaluate a module on a dataset
    run_optimize()             — Optimize a module and save compiled result
"""

from agent.providers.dspy.lm_adapter import get_dspy_lm
from agent.providers.dspy.module_factory import ModuleFactory
from agent.providers.dspy.signature_factory import SignatureFactory
from agent.providers.dspy.optimizer_factory import OptimizerFactory, run_optimize
from agent.providers.dspy.metric_factory import MetricFactory
from agent.providers.dspy.example_loader import ExampleLoader
from agent.providers.dspy.adapter_factory import AdapterFactory
from agent.providers.dspy.tool_adapter import DSPyToolAdapter
from agent.providers.dspy.mcp_adapter import MCPToolAdapter
from agent.providers.dspy.parallel import ParallelRunner
from agent.providers.dspy.evaluate import run_evaluate
