"""Airflow REST API tools.

Tools: check_dag_status (READ), get_task_logs (READ), trigger_dag (WRITE), clear_task (WRITE).
Uses AIRFLOW_BASE_URL and AIRFLOW_TOKEN env vars. Graceful fallback if unavailable.
"""

from __future__ import annotations

import os

from langchain_core.tools import tool

from agent.tools.base import ToolPermission, ToolRegistry

AIRFLOW_BASE_URL = os.getenv("AIRFLOW_BASE_URL", "")
AIRFLOW_TOKEN = os.getenv("AIRFLOW_TOKEN", "")


def _airflow_available() -> bool:
    return bool(AIRFLOW_BASE_URL)


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    if AIRFLOW_TOKEN:
        h["Authorization"] = f"Bearer {AIRFLOW_TOKEN}"
    return h


@tool
def check_dag_status(dag_id: str) -> str:
    """Check the status of an Airflow DAG. Returns recent DAG runs with state."""
    if not _airflow_available():
        return f"[mock] DAG '{dag_id}' last run: success (2h ago). No active runs."
    import httpx
    try:
        r = httpx.get(f"{AIRFLOW_BASE_URL}/api/v1/dags/{dag_id}/dagRuns", headers=_headers(), params={"limit": 3})
        r.raise_for_status()
        runs = r.json().get("dag_runs", [])
        return "\n".join(f"Run {run['dag_run_id']}: {run['state']}" for run in runs) or "No runs found"
    except Exception as e:
        return f"Error checking DAG status: {e}"


@tool
def get_task_logs(dag_id: str, run_id: str, task_id: str) -> str:
    """Get logs for a specific Airflow task instance."""
    if not _airflow_available():
        return f"[mock] Logs for {dag_id}/{run_id}/{task_id}:\n[2026-05-30 14:32:01] Task started\n[2026-05-30 14:32:45] ERROR: Container killed (exit 137 - OOM)"
    import httpx
    try:
        url = f"{AIRFLOW_BASE_URL}/api/v1/dags/{dag_id}/dagRuns/{run_id}/taskInstances/{task_id}/logs/1"
        r = httpx.get(url, headers=_headers())
        r.raise_for_status()
        return r.text[:2000]
    except Exception as e:
        return f"Error getting task logs: {e}"


@tool
def trigger_dag(dag_id: str, conf: str = "{}") -> str:
    """Trigger an Airflow DAG run. Requires approval (WRITE)."""
    if not _airflow_available():
        return f"[mock] Triggered DAG '{dag_id}' with conf={conf}. Run ID: manual__2026-05-31T00:00:00"
    import httpx
    try:
        r = httpx.post(
            f"{AIRFLOW_BASE_URL}/api/v1/dags/{dag_id}/dagRuns",
            headers=_headers(),
            json={"conf": conf},
        )
        r.raise_for_status()
        return f"Triggered: {r.json().get('dag_run_id')}"
    except Exception as e:
        return f"Error triggering DAG: {e}"


@tool
def clear_task(dag_id: str, run_id: str, task_id: str) -> str:
    """Clear a failed Airflow task to allow retry. Requires approval (WRITE)."""
    if not _airflow_available():
        return f"[mock] Cleared task '{task_id}' in {dag_id}/{run_id}. Task will be retried."
    import httpx
    try:
        r = httpx.post(
            f"{AIRFLOW_BASE_URL}/api/v1/dags/{dag_id}/clearTaskInstances",
            headers=_headers(),
            json={"task_ids": [task_id], "dag_run_id": run_id},
        )
        r.raise_for_status()
        return f"Cleared task '{task_id}'"
    except Exception as e:
        return f"Error clearing task: {e}"


def register_airflow_tools(registry: ToolRegistry) -> None:
    """Register all Airflow tools with their default permissions."""
    registry.register("check_dag_status", ToolPermission.READ, check_dag_status)
    registry.register("get_task_logs", ToolPermission.READ, get_task_logs)
    registry.register("trigger_dag", ToolPermission.WRITE, trigger_dag)
    registry.register("clear_task", ToolPermission.WRITE, clear_task)
