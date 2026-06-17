"""Mem0-based memory: knowledge store + incident memory + plan cache + agent findings."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from agent.core.interfaces import MemoryProvider


# --- Memory Backend Implementations ---

class Mem0Backend(MemoryProvider):
    """Mem0 + Qdrant-based memory backend."""

    def __init__(self, db_path: str):
        from mem0 import Memory

        Path(db_path).mkdir(parents=True, exist_ok=True)
        
        # Respect OPENAI_BASE_URL for custom endpoints
        llm_config = {"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini")}
        embedder_config = {"model": "text-embedding-3-small"}
        if os.getenv("OPENAI_BASE_URL"):
            llm_config["openai_base_url"] = os.getenv("OPENAI_BASE_URL")
            embedder_config["openai_base_url"] = os.getenv("OPENAI_BASE_URL")
        
        config = {
            "vector_store": {"provider": "qdrant", "config": {"path": db_path}},
            "llm": {"provider": "openai", "config": llm_config},
            "embedder": {"provider": "openai", "config": embedder_config},
            "history_db_path": str(Path(db_path) / "history.db"),
        }
        self._mem = Memory.from_config(config)

    def add(self, content: str, **kwargs) -> None:
        self._mem.add(content, **kwargs)

    def search(self, query: str, top_k: int = 5, **kwargs) -> list[dict]:
        results = self._mem.search(query, top_k=top_k, **kwargs)
        return results.get("results", [])

    def close(self) -> None:
        try:
            if hasattr(self._mem, 'vector_store') and hasattr(self._mem.vector_store, 'client'):
                self._mem.vector_store.client.close()
        except Exception:
            pass


class InMemoryBackend(MemoryProvider):
    """Simple in-memory backend for testing."""

    def __init__(self):
        self._store: list[dict] = []

    def add(self, content: str, **kwargs) -> None:
        self._store.append({"memory": content, "metadata": kwargs})

    def search(self, query: str, top_k: int = 5, **kwargs) -> list[dict]:
        # Simple substring match for testing
        results = [e for e in self._store if query.lower() in e["memory"].lower()]
        return results[:top_k]

    def close(self) -> None:
        pass


# Registry
MEMORY_PROVIDERS: dict[str, type[MemoryProvider]] = {
    "mem0": Mem0Backend,
    "none": InMemoryBackend,
}


_instances: dict[str, MemoryProvider] = {}


def _get_backend(provider: str, db_path: str) -> MemoryProvider:
    key = f"{provider}:{db_path}"
    if key not in _instances:
        cls = MEMORY_PROVIDERS.get(provider)
        if not cls:
            raise ValueError(f"Unsupported memory provider '{provider}'. Supported: {', '.join(MEMORY_PROVIDERS.keys())}")
        if provider == "none":
            _instances[key] = cls()
        else:
            _instances[key] = cls(db_path)
    return _instances[key]


# Freshness rules (days)
FRESHNESS_RULES: dict[str, int] = {
    "researcher": 7,
    "diagnostics": 30,
    "executor": 14,
}


class MemoryStore:
    """Unified memory layer: knowledge, incidents, plan cache, agent findings."""

    def __init__(self, db_path: str | None = None, provider: str = "mem0", logger=None) -> None:
        if db_path is None:
            try:
                from agent.config import Settings
                db_path = Settings(_env_file=None, _cli_parse_args=False).memory.db_path
            except Exception:
                db_path = ".data/mem0"
        self._backend = _get_backend(provider, db_path)
        self._logger = logger

    def close(self):
        """Close underlying connections."""
        self._backend.close()

    def _log(self, event: str, **kwargs):
        if self._logger:
            self._logger.info(event, **kwargs)

    # --- Knowledge ---

    def index_knowledge(self, directory: str, agent_id: str) -> int:
        """Index all .md files from a directory into memory scoped by agent_id."""
        count = 0
        for path in Path(directory).rglob("*.md"):
            content = path.read_text(encoding="utf-8")
            if content.strip():
                self._backend.add(
                    content,
                    agent_id=agent_id,
                    metadata={"source": str(path), "type": "knowledge"},
                )
                count += 1
        self._log("memory_indexed", agent_id=agent_id, directory=directory, count=count)
        return count

    def search_knowledge(self, query: str, agent_id: str, top_k: int = 5) -> list[str]:
        """Search knowledge scoped to an agent_id."""
        results = self._backend.search(
            query, filters={"agent_id": agent_id}, top_k=top_k
        )
        hits = [r["memory"] for r in results]
        self._log("memory_search_knowledge", agent_id=agent_id, query=query[:100], top_k=top_k, hits=len(hits))
        return hits

    # --- Incidents ---

    def save_incident(self, problem: str, resolution: str, metadata: dict | None = None) -> None:
        """Save a resolved incident for future retrieval."""
        content = f"Problem: {problem}\nResolution: {resolution}"
        meta = {"type": "incident", **(metadata or {})}
        self._backend.add(content, user_id="incidents", metadata=meta)
        self._log("memory_save_incident", problem=problem[:100])

    def search_incidents(self, problem_description: str, top_k: int = 3) -> list[dict]:
        """Find similar past incidents."""
        results = self._backend.search(
            problem_description, filters={"user_id": "incidents"}, top_k=top_k
        )
        incidents = []
        for r in results:
            if r.get("metadata", {}).get("type") == "incident":
                incidents.append({"memory": r["memory"], "score": r.get("score", 0)})
        self._log("memory_search_incidents", query=problem_description[:100], top_k=top_k, hits=len(incidents))
        return incidents

    # --- Plan Cache (Orchestrator) ---

    def save_plan(self, problem_pattern: str, plan: dict) -> None:
        """Save a verified resolution plan for future reuse."""
        now = datetime.now(timezone.utc).isoformat()
        content = f"Plan for: {problem_pattern}\n{json.dumps(plan, default=str)}"
        meta = {
            "type": "plan",
            "problem_pattern": problem_pattern,
            "verified": True,
            "created_at": now,
            "last_used": now,
            "times_used": 1,
        }
        self._backend.add(content, user_id="plans", metadata=meta)
        self._log("memory_save_plan", problem_pattern=problem_pattern[:100], verified=True)

    def search_plans(self, problem_description: str, top_k: int = 3) -> list[dict]:
        """Search for cached plans matching a problem description."""
        results = self._backend.search(
            problem_description, filters={"user_id": "plans"}, top_k=top_k
        )
        plans = []
        for r in results:
            meta = r.get("metadata", {})
            if meta.get("type") == "plan" and meta.get("verified") is not False:
                plans.append({
                    "memory": r["memory"],
                    "score": r.get("score", 0),
                    "metadata": meta,
                })
        self._log("memory_search_plans", query=problem_description[:100], top_k=top_k, hits=len(plans))
        return plans

    def save_plan_failure(self, problem_pattern: str, plan: dict, failure_reason: str) -> None:
        """Record a failed plan so it's not reused for the same scenario."""
        now = datetime.now(timezone.utc).isoformat()
        content = (
            f"FAILED Plan for: {problem_pattern}\n"
            f"Reason: {failure_reason}\n"
            f"{json.dumps(plan, default=str)}"
        )
        meta = {
            "type": "plan",
            "problem_pattern": problem_pattern,
            "verified": False,
            "failure_reason": failure_reason,
            "created_at": now,
        }
        self._backend.add(content, user_id="plans", metadata=meta)
        self._log("memory_save_plan_failure", problem_pattern=problem_pattern[:100], failure_reason=failure_reason[:100])

    # --- Subagent Findings (Per-Agent Memory) ---

    def save_findings(self, agent_id: str, topic: str, findings: str, sources: list[str] | None = None) -> None:
        """Save agent findings for future reuse across sessions."""
        now = datetime.now(timezone.utc).isoformat()
        content = f"Topic: {topic}\nFindings: {findings}"
        meta = {
            "type": "findings",
            "topic": topic,
            "last_updated": now,
            "sources": json.dumps(sources or []),
        }
        self._backend.add(content, agent_id=agent_id, metadata=meta)
        self._log("memory_save_findings", agent_id=agent_id, topic=topic[:100])

    def search_findings(self, query: str, agent_id: str, top_k: int = 3) -> list[dict]:
        """Search agent's own findings. Returns results with freshness info."""
        results = self._backend.search(
            query, filters={"agent_id": agent_id}, top_k=top_k
        )
        max_age = FRESHNESS_RULES.get(agent_id, 14)
        now = datetime.now(timezone.utc)

        findings = []
        for r in results:
            meta = r.get("metadata", {})
            if meta.get("type") != "findings":
                continue
            last_updated = meta.get("last_updated", "")
            try:
                updated_dt = datetime.fromisoformat(last_updated)
                days_old = (now - updated_dt).days
            except (ValueError, TypeError):
                days_old = max_age + 1

            findings.append({
                "memory": r["memory"],
                "score": r.get("score", 0),
                "is_fresh": days_old <= max_age and not meta.get("invalidated"),
                "days_old": days_old,
                "metadata": meta,
            })

        fresh_count = sum(1 for f in findings if f["is_fresh"])
        self._log(
            "memory_search_findings",
            agent_id=agent_id, query=query[:100], top_k=top_k,
            hits=len(findings), fresh=fresh_count,
        )
        return findings

    def invalidate_findings(self, agent_id: str, topic: str) -> None:
        """Force-invalidate cached findings for a topic."""
        now = datetime.now(timezone.utc).isoformat()
        content = f"INVALIDATED: {topic}"
        meta = {
            "type": "findings",
            "topic": topic,
            "last_updated": now,
            "invalidated": True,
        }
        self._backend.add(content, agent_id=agent_id, metadata=meta)
        self._log("memory_invalidate_findings", agent_id=agent_id, topic=topic[:100])

    def update_findings(self, agent_id: str, topic: str, findings: str, sources: list[str] | None = None) -> None:
        """Force-update findings for a topic (overwrite stale/invalid entry).

        Use when: agent re-researched and found a better answer.
        This saves fresh findings that will supersede the invalidated ones.
        """
        self.save_findings(agent_id=agent_id, topic=topic, findings=findings, sources=sources)
        self._log("memory_update_findings", agent_id=agent_id, topic=topic[:100])
