"""Unit tests for DSPy providers — Sprint 1 & 2."""

import json
import pytest
import dspy

from agent.providers.dspy.lm_adapter import get_dspy_lm, _PROVIDER_PREFIX
from agent.providers.dspy.module_factory import ModuleFactory
from agent.providers.dspy.signature_factory import SignatureFactory
from agent.providers.dspy.tool_adapter import DSPyToolAdapter
from agent.providers.dspy.example_loader import ExampleLoader
from agent.providers.dspy.adapter_factory import AdapterFactory


# --- Sprint 1: LM Adapter ---

class TestLMAdapter:

    def test_returns_dspy_lm(self):
        lm = get_dspy_lm()
        assert isinstance(lm, dspy.LM)

    def test_model_string_has_provider_prefix(self):
        lm = get_dspy_lm()
        assert "/" in lm.model

    def test_provider_prefix_mapping(self):
        assert _PROVIDER_PREFIX["openai"] == "openai"
        assert _PROVIDER_PREFIX["anthropic"] == "anthropic"
        assert _PROVIDER_PREFIX["ollama"] == "ollama_chat"

    def test_base_url_mapped_to_api_base(self):
        lm = get_dspy_lm()
        # If config has base_url, it should be in kwargs as api_base
        if lm.kwargs.get("api_base"):
            assert "localhost" in lm.kwargs["api_base"] or "http" in lm.kwargs["api_base"]


# --- Sprint 1: Module Factory ---

class TestModuleFactory:

    def test_create_predict(self):
        m = ModuleFactory.create("predict", "question -> answer")
        assert isinstance(m, dspy.Predict)

    def test_create_chain_of_thought(self):
        m = ModuleFactory.create("chain_of_thought", "question -> answer")
        assert isinstance(m, dspy.ChainOfThought)

    def test_create_react(self):
        m = ModuleFactory.create("react", "question -> answer", tools=[])
        assert isinstance(m, dspy.ReAct)

    def test_react_with_max_iters(self):
        m = ModuleFactory.create("react", "question -> answer", tools=[], max_iters=3)
        assert isinstance(m, dspy.ReAct)

    def test_invalid_module_type_raises(self):
        with pytest.raises(ValueError, match="Unknown DSPy module type"):
            ModuleFactory.create("invalid_type", "q -> a")


# --- Sprint 1: Signature Factory ---

class TestSignatureFactory:

    def test_from_string_simple(self):
        sig = SignatureFactory.from_string("question -> answer")
        assert sig == "question -> answer"

    def test_from_string_with_instruction(self):
        sig = SignatureFactory.from_string("question -> answer", instruction="Answer it")
        assert "question" in sig.fields
        assert "answer" in sig.fields

    def test_from_string_invalid_raises(self):
        with pytest.raises(ValueError, match="Invalid signature"):
            SignatureFactory.from_string("no_arrow_here")

    def test_from_config_basic(self):
        sig = SignatureFactory.from_config({
            "signature": "problem -> diagnosis",
            "instruction": "Diagnose",
        })
        assert "problem" in sig.fields
        assert "diagnosis" in sig.fields

    def test_from_config_with_fields(self):
        sig = SignatureFactory.from_config({
            "signature": "problem -> diagnosis, confidence",
            "fields": [
                {"name": "diagnosis", "description": "Root cause"},
                {"name": "confidence", "description": "high|medium|low"},
            ],
        })
        assert sig.fields["diagnosis"].json_schema_extra["desc"] == "Root cause"
        assert sig.fields["confidence"].json_schema_extra["desc"] == "high|medium|low"

    def test_from_config_missing_signature_raises(self):
        with pytest.raises(ValueError, match="must include 'signature'"):
            SignatureFactory.from_config({"instruction": "no sig"})

    def test_from_config_invalid_signature_raises(self):
        with pytest.raises(ValueError, match="Invalid signature"):
            SignatureFactory.from_config({"signature": "no_arrow"})


# --- Sprint 2: Tool Adapter ---

class TestToolAdapter:

    def _get_registry(self):
        from agent.tools.base import ToolRegistry
        from agent.tools.filesystem import register_filesystem_tools
        registry = ToolRegistry()
        register_filesystem_tools(registry)
        return registry

    def test_wrap_single_tool(self):
        registry = self._get_registry()
        lc_tools = registry.get_by_names(["fs_read"])
        dspy_tool = DSPyToolAdapter.wrap(lc_tools[0])
        assert isinstance(dspy_tool, dspy.Tool)
        assert dspy_tool.name == "fs_read"

    def test_from_registry(self):
        registry = self._get_registry()
        tools = DSPyToolAdapter.from_registry(registry, ["fs_read", "fs_write"])
        assert len(tools) == 2
        names = [t.name for t in tools]
        assert "fs_read" in names
        assert "fs_write" in names

    def test_from_registry_skips_unknown(self):
        registry = self._get_registry()
        tools = DSPyToolAdapter.from_registry(registry, ["fs_read", "nonexistent_tool"])
        assert len(tools) == 1

    def test_wrapped_tool_callable(self):
        registry = self._get_registry()
        tools = DSPyToolAdapter.from_registry(registry, ["fs_read"])
        result = tools[0](path="README.md")
        assert "AI Agent LangGraph" in result


# --- Sprint 2: Example Loader ---

class TestExampleLoader:

    def test_load_jsonl(self, tmp_path):
        jsonl = tmp_path / "examples.jsonl"
        jsonl.write_text(
            '{"question": "Q1", "answer": "A1"}\n'
            '{"question": "Q2", "answer": "A2"}\n'
        )
        examples = ExampleLoader.load(str(jsonl), input_keys=["question"])
        assert len(examples) == 2
        assert examples[0].question == "Q1"
        assert examples[0].answer == "A1"

    def test_load_with_input_keys(self, tmp_path):
        jsonl = tmp_path / "ex.jsonl"
        jsonl.write_text('{"q": "hi", "a": "hello"}\n')
        examples = ExampleLoader.load(str(jsonl), input_keys=["q"])
        assert list(examples[0].inputs().keys()) == ["q"]

    def test_missing_file_returns_empty(self):
        examples = ExampleLoader.load("/nonexistent/path.jsonl")
        assert examples == []

    def test_skips_invalid_json_lines(self, tmp_path):
        jsonl = tmp_path / "bad.jsonl"
        jsonl.write_text('{"valid": "yes"}\nnot json\n{"also": "valid"}\n')
        examples = ExampleLoader.load(str(jsonl))
        assert len(examples) == 2


# --- Sprint 2: Adapter Factory ---

class TestAdapterFactory:

    def test_create_chat(self):
        a = AdapterFactory.create("chat")
        assert isinstance(a, dspy.ChatAdapter)

    def test_create_json(self):
        a = AdapterFactory.create("json")
        assert isinstance(a, dspy.JSONAdapter)

    def test_create_xml(self):
        a = AdapterFactory.create("xml")
        assert isinstance(a, dspy.XMLAdapter)

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="Unknown adapter"):
            AdapterFactory.create("invalid")
