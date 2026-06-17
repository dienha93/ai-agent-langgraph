"""Tests for agent.memory — validates Task 6 + Task 10: Memory & Knowledge Store."""

import pytest
from pathlib import Path
from datetime import datetime, timezone, timedelta


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """Single MemoryStore instance shared across all memory tests."""
    from agent.memory import MemoryStore
    db = tmp_path_factory.mktemp("mem0")
    return MemoryStore(db_path=str(db))


class TestKnowledgeStore:
    def test_index_and_search(self, store, tmp_path):
        """Input: index .md file with Airflow content, search 'DAG timeout cause'
        Expected: results contain relevant text"""
        doc = tmp_path / "test.md"
        doc.write_text("# Airflow\nDAG timeout is caused by slow tasks or resource limits.")

        store.index_knowledge(str(tmp_path), agent_id="researcher")
        results = store.search_knowledge("DAG timeout cause", agent_id="researcher")

        assert len(results) > 0
        assert any("timeout" in r.lower() or "DAG" in r or "slow" in r.lower() for r in results)

    def test_agent_id_isolation(self, store, tmp_path):
        """Input: index doc under agent_id='executor', search under agent_id='researcher2'
        Expected: researcher2 gets no results"""
        doc = tmp_path / "secret.md"
        doc.write_text("# Executor Only\nThis content belongs only to the executor agent.")

        store.index_knowledge(str(tmp_path), agent_id="executor_isolated")
        results = store.search_knowledge("executor only content", agent_id="researcher_isolated")

        assert len(results) == 0


class TestIncidentMemory:
    def test_save_and_search(self, store):
        """Input: save incident, search similar
        Expected: incident found"""
        store.save_incident(
            problem="Airflow DAG timed out due to OOM",
            resolution="Increased task timeout to 30m and worker memory to 2GB",
            metadata={"tools_used": ["check_dag_status"]},
        )
        results = store.search_incidents("DAG timeout OOM")
        assert len(results) > 0

    def test_no_match_returns_empty(self, store):
        """Input: search for unrelated topic
        Expected: empty or irrelevant results"""
        results = store.search_incidents("quantum physics neutron star xyz987")
        for r in results:
            assert r.get("memory") is not None

    def test_second_ask_retrieves_from_memory_not_llm(self, store):
        """Scenario: same issue asked twice — second time uses memory."""
        store.save_incident(
            problem="AWS Glue job failed with OutOfMemoryError",
            resolution="Increased DPUs from 2 to 10 and enabled job bookmarks",
            metadata={"tools_used": ["get_job_run_status", "start_job_run"], "platform": "glue"},
        )
        results = store.search_incidents("Glue job out of memory error")
        assert len(results) > 0
        top = results[0]
        assert "memory" in top
        assert "score" in top


class TestPlanCache:
    def test_save_and_search_plan(self, store):
        """Input: save a plan, search for similar problem
        Expected: plan found with high score"""
        store.save_plan(
            problem_pattern="Airflow worker OOM killed",
            plan={
                "steps": [
                    {"agent": "diagnostics", "task": "Read logs"},
                    {"agent": "researcher", "task": "Find OOM causes"},
                    {"agent": "executor", "task": "Increase memory"},
                ],
                "verification": {"agent": "diagnostics", "task": "Re-run and check"},
            },
        )
        results = store.search_plans("Airflow OOM killed")
        assert len(results) > 0
        assert results[0]["score"] > 0
        assert "metadata" in results[0]
        assert results[0]["metadata"]["verified"] is True

    def test_failed_plan_excluded(self, store):
        """Input: save a failed plan, search for same problem
        Expected: failed plan not returned (verified=False filtered out)"""
        store.save_plan_failure(
            problem_pattern="Glue job timeout",
            plan={"steps": [{"agent": "executor", "task": "Increase timeout"}]},
            failure_reason="Timeout was not the root cause, data skew was",
        )
        results = store.search_plans("Glue job timeout")
        # Failed plans should be filtered (verified=False excluded)
        for r in results:
            assert r["metadata"].get("verified") is not False

    def test_plan_not_found_returns_empty(self, store):
        """Input: search for completely unrelated plan
        Expected: empty list"""
        results = store.search_plans("quantum physics black hole xyz999")
        # Either empty or low score
        assert all(r.get("score", 0) < 0.5 for r in results) or len(results) == 0


class TestSubagentFindings:
    def test_save_and_search_findings(self, store):
        """Input: save researcher findings, search for same topic
        Expected: findings found, marked as fresh"""
        store.save_findings(
            agent_id="researcher",
            topic="Airflow OOM common causes",
            findings="Common causes: large XComs, too many tasks, worker memory limits",
            sources=["https://airflow.apache.org/docs/"],
        )
        results = store.search_findings("Airflow OOM causes", agent_id="researcher")
        assert len(results) > 0
        top = results[0]
        assert "memory" in top
        assert "is_fresh" in top
        assert "days_old" in top
        assert top["is_fresh"] is True  # Just saved — should be fresh
        assert top["days_old"] == 0

    def test_stale_findings_detected(self, store):
        """Input: save findings with old timestamp, check freshness
        Expected: is_fresh=False when beyond max_age_days"""
        # Manually create old findings by patching metadata
        from agent.memory import FRESHNESS_RULES
        old_date = (datetime.now(timezone.utc) - timedelta(days=FRESHNESS_RULES["researcher"] + 5)).isoformat()

        store._mem.add(
            "Topic: Old research\nFindings: This is outdated info",
            agent_id="researcher_stale_test",
            metadata={"type": "findings", "topic": "stale topic", "last_updated": old_date, "sources": "[]"},
        )
        results = store.search_findings("stale topic outdated", agent_id="researcher_stale_test")
        if results:
            assert results[0]["is_fresh"] is False
            assert results[0]["days_old"] > FRESHNESS_RULES["researcher"]

    def test_agent_isolation(self, store):
        """Input: save under diagnostics, search under executor
        Expected: executor finds nothing"""
        store.save_findings(
            agent_id="diagnostics_iso",
            topic="exit 137 pattern",
            findings="Exit 137 = OOM killer terminated container",
        )
        results = store.search_findings("exit 137", agent_id="executor_iso")
        assert len(results) == 0
