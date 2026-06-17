"""Unit tests for ConversationTracer and traces_to_dspy_examples."""

import json
import pytest

from agent.providers.dspy.tracer import ConversationTracer, traces_to_dspy_examples


class TestConversationTracer:

    def test_creates_trace_file(self, tmp_path):
        tracer = ConversationTracer(output_dir=str(tmp_path))
        assert tmp_path.exists()
        assert "trace_" in tracer.path
        tracer.close()

    def test_trace_writes_jsonl(self, tmp_path):
        tracer = ConversationTracer(output_dir=str(tmp_path))
        tracer.trace("researcher", "user", "What is Airflow?")
        tracer.trace("researcher", "assistant", "A workflow platform")
        tracer.close()

        lines = open(tracer.path).readlines()
        assert len(lines) == 2
        first = json.loads(lines[0])
        assert first["agent"] == "researcher"
        assert first["role"] == "user"
        assert first["content"] == "What is Airflow?"
        assert "timestamp" in first

    def test_trace_with_metadata(self, tmp_path):
        tracer = ConversationTracer(output_dir=str(tmp_path))
        tracer.trace("executor", "tool_call", "restart_job", metadata={"args": {"job_id": "123"}})
        tracer.close()

        entry = json.loads(open(tracer.path).readline())
        assert entry["metadata"]["args"]["job_id"] == "123"

    def test_multiple_agents(self, tmp_path):
        tracer = ConversationTracer(output_dir=str(tmp_path))
        tracer.trace("supervisor", "system", "You are an orchestrator")
        tracer.trace("supervisor", "user", "Fix my DAG")
        tracer.trace("researcher", "user", "Find root cause of DAG failure")
        tracer.trace("researcher", "assistant", "OOM error in task X")
        tracer.close()

        lines = [json.loads(l) for l in open(tracer.path).readlines()]
        assert len(lines) == 4
        agents = [l["agent"] for l in lines]
        assert "supervisor" in agents
        assert "researcher" in agents


class TestTracesToDspyExamples:

    def _write_trace(self, tmp_path, lines):
        trace_path = tmp_path / "trace.jsonl"
        trace_path.write_text("\n".join(json.dumps(l) for l in lines))
        return str(trace_path)

    def test_extracts_user_assistant_pairs(self, tmp_path):
        trace_path = self._write_trace(tmp_path, [
            {"timestamp": "t1", "agent": "researcher", "role": "system", "content": "You research"},
            {"timestamp": "t2", "agent": "researcher", "role": "user", "content": "What is X?"},
            {"timestamp": "t3", "agent": "researcher", "role": "assistant", "content": "X is Y"},
        ])

        out = traces_to_dspy_examples(trace_path, "researcher")
        examples = [json.loads(l) for l in open(out).readlines()]
        assert len(examples) == 1
        assert examples[0]["input"] == "What is X?"
        assert examples[0]["output"] == "X is Y"
        assert examples[0]["system_prompt"] == "You research"

    def test_filters_by_agent_name(self, tmp_path):
        trace_path = self._write_trace(tmp_path, [
            {"timestamp": "t1", "agent": "researcher", "role": "user", "content": "Q1"},
            {"timestamp": "t2", "agent": "researcher", "role": "assistant", "content": "A1"},
            {"timestamp": "t3", "agent": "diagnostics", "role": "user", "content": "Q2"},
            {"timestamp": "t4", "agent": "diagnostics", "role": "assistant", "content": "A2"},
        ])

        out = traces_to_dspy_examples(trace_path, "diagnostics")
        examples = [json.loads(l) for l in open(out).readlines()]
        assert len(examples) == 1
        assert examples[0]["input"] == "Q2"

    def test_empty_trace_produces_empty_file(self, tmp_path):
        trace_path = self._write_trace(tmp_path, [])
        out = traces_to_dspy_examples(trace_path, "researcher")
        assert open(out).read() == ""

    def test_multiple_turns_same_agent(self, tmp_path):
        trace_path = self._write_trace(tmp_path, [
            {"timestamp": "t1", "agent": "researcher", "role": "user", "content": "Q1"},
            {"timestamp": "t2", "agent": "researcher", "role": "assistant", "content": "A1"},
            {"timestamp": "t3", "agent": "researcher", "role": "user", "content": "Q2"},
            {"timestamp": "t4", "agent": "researcher", "role": "assistant", "content": "A2"},
        ])

        out = traces_to_dspy_examples(trace_path, "researcher")
        examples = [json.loads(l) for l in open(out).readlines()]
        assert len(examples) == 2
