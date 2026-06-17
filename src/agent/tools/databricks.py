"""Databricks SDK tools.

Tools: get_cluster_info (READ), get_job_run_status (READ), restart_cluster (WRITE).
Uses DATABRICKS_HOST and DATABRICKS_TOKEN env vars. Graceful fallback if unavailable.
"""

from __future__ import annotations

import os

from langchain_core.tools import tool

from agent.tools.base import ToolPermission, ToolRegistry

DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")


def _databricks_available() -> bool:
    return bool(DATABRICKS_HOST and DATABRICKS_TOKEN)


@tool
def get_cluster_info(cluster_id: str) -> str:
    """Get Databricks cluster status, specs, and recent events."""
    if not _databricks_available():
        return f"[mock] Cluster '{cluster_id}': RUNNING, 4 workers (i3.xlarge), 85% memory usage, uptime 12h."
    import httpx
    try:
        r = httpx.get(
            f"{DATABRICKS_HOST}/api/2.0/clusters/get",
            headers={"Authorization": f"Bearer {DATABRICKS_TOKEN}"},
            params={"cluster_id": cluster_id},
        )
        r.raise_for_status()
        c = r.json()
        return f"Cluster: {c.get('cluster_name')}, State: {c.get('state')}, Workers: {c.get('num_workers')}, Type: {c.get('node_type_id')}"
    except Exception as e:
        return f"Error getting cluster info: {e}"


@tool
def get_job_run_status(run_id: str) -> str:
    """Get Databricks job run status and result."""
    if not _databricks_available():
        return f"[mock] Job run '{run_id}': FAILED. Error: SparkOutOfMemoryError. Duration: 23min."
    import httpx
    try:
        r = httpx.get(
            f"{DATABRICKS_HOST}/api/2.1/jobs/runs/get",
            headers={"Authorization": f"Bearer {DATABRICKS_TOKEN}"},
            params={"run_id": run_id},
        )
        r.raise_for_status()
        run = r.json()
        state = run.get("state", {})
        return f"Run {run_id}: {state.get('life_cycle_state')} / {state.get('result_state', 'N/A')}. Message: {state.get('state_message', '')[:200]}"
    except Exception as e:
        return f"Error getting job run: {e}"


@tool
def restart_cluster(cluster_id: str) -> str:
    """Restart a Databricks cluster. Requires approval (WRITE)."""
    if not _databricks_available():
        return f"[mock] Restarting cluster '{cluster_id}'. Cluster will be available in ~3 minutes."
    import httpx
    try:
        r = httpx.post(
            f"{DATABRICKS_HOST}/api/2.0/clusters/restart",
            headers={"Authorization": f"Bearer {DATABRICKS_TOKEN}"},
            json={"cluster_id": cluster_id},
        )
        r.raise_for_status()
        return f"Cluster '{cluster_id}' restart initiated."
    except Exception as e:
        return f"Error restarting cluster: {e}"


def register_databricks_tools(registry: ToolRegistry) -> None:
    """Register all Databricks tools with their default permissions."""
    registry.register("get_cluster_info", ToolPermission.READ, get_cluster_info)
    registry.register("get_job_run_status", ToolPermission.READ, get_job_run_status)
    registry.register("restart_cluster", ToolPermission.WRITE, restart_cluster)
