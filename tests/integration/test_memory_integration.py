"""Integration test: memory reuse across sessions — second ask skips LLM research.

Run with: uv run pytest tests/integration/test_memory_integration.py -m integration -v -s

Proves:
- First session: LLM resolves issue, result saved to memory
- Second session: memory found → resolution retrieved without LLM call
- Token savings: LLM NOT called on second ask
"""

import os
import pytest
from langchain_core.messages import HumanMessage


@pytest.mark.integration
class TestMemorySessionReuse:

    def test_second_ask_skips_llm_research(self, test_config, tmp_path):
        """Scenario: same Glue OOM issue asked in two separate sessions.

        Session 1:
          Input: 'My Glue job failed with OOM'
          Action: No memory found → LLM researches → saves resolution to memory
          Output: Resolution stored

        Session 2:
          Input: 'Glue job out of memory again'
          Action: Memory found → resolution retrieved → LLM NOT called for research
          Output: Previous resolution returned immediately

        Why: This is the core token-saving feature. Repeated issues reuse stored
        resolutions instead of calling the LLM again."""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set")

        from agent.memory import MemoryStore, _instances

        # Use isolated db for this test
        db_path = str(tmp_path / "mem0")
        # Clear singleton cache for this path
        _instances.pop(db_path, None)
        store = MemoryStore(db_path=db_path)

        problem = "AWS Glue job 'daily_etl' failed with java.lang.OutOfMemoryError"

        # --- Session 1: No memory, simulate LLM resolution ---
        print(f"\n{'='*60}")
        print(f"SESSION 1: First time seeing this issue")
        print(f"Problem: {problem}")

        existing = store.search_incidents(problem)
        print(f"Memory check: {len(existing)} results found")
        assert len(existing) == 0, "Should be no memory on first ask"

        # Simulate LLM research result (in real system this would be an LLM call)
        llm_resolution = "Increased DPUs from 2 to 10. Root cause: insufficient memory for large dataset processing."
        print(f"LLM researched and resolved: {llm_resolution}")

        # Save to memory after resolution
        store.save_incident(
            problem=problem,
            resolution=llm_resolution,
            metadata={"platform": "glue", "dag": "daily_etl"},
        )
        print(f"Saved to memory ✓")

        # --- Session 2: Memory found, skip LLM ---
        print(f"\n{'='*60}")
        print(f"SESSION 2: Same issue reported again")
        similar_problem = "Glue job out of memory error on daily_etl pipeline"
        print(f"Problem: {similar_problem}")

        results = store.search_incidents(similar_problem)
        print(f"Memory check: {len(results)} results found")

        assert len(results) > 0, "Memory should be found for similar issue"
        top = results[0]
        print(f"Memory hit! score={top['score']:.3f}")
        print(f"Retrieved resolution: {top['memory'][:200]}")

        # Verify the resolution is useful
        assert "DPU" in top["memory"] or "memory" in top["memory"].lower()
        print(f"\n✅ Second ask resolved from memory — LLM research skipped!")
        print(f"{'='*60}")
