"""AWS Glue tools (boto3).

Tools: get_job_status (READ), get_job_logs (READ), start_glue_job (WRITE).
Uses AWS credentials from environment/profile. Graceful fallback if unavailable.
"""

from __future__ import annotations

import os

from langchain_core.tools import tool

from agent.tools.base import ToolPermission, ToolRegistry


def _glue_available() -> bool:
    """Check if AWS credentials are configured and boto3 is available."""
    try:
        import boto3  # noqa: F401
        return bool(os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_PROFILE"))
    except ImportError:
        return False


@tool
def get_job_status(job_name: str, run_id: str = "") -> str:
    """Get status of an AWS Glue job run. If run_id not specified, gets the latest."""
    if not _glue_available():
        return f"[mock] Glue job '{job_name}' latest run: FAILED (OutOfMemoryError). Duration: 45min. DPUs: 2."
    import boto3
    try:
        client = boto3.client("glue")
        if run_id:
            resp = client.get_job_run(JobName=job_name, RunId=run_id)
            run = resp["JobRun"]
        else:
            resp = client.get_job_runs(JobName=job_name, MaxResults=1)
            run = resp["JobRuns"][0] if resp["JobRuns"] else None
        if not run:
            return f"No runs found for job '{job_name}'"
        return f"Job: {job_name}, State: {run['JobRunState']}, Duration: {run.get('ExecutionTime', 0)}s, DPUs: {run.get('AllocatedCapacity', 'N/A')}"
    except Exception as e:
        return f"Error getting job status: {e}"


@tool
def get_job_logs(job_name: str, run_id: str) -> str:
    """Get CloudWatch logs for a Glue job run."""
    if not _glue_available():
        return f"[mock] Logs for {job_name}/{run_id}:\njava.lang.OutOfMemoryError: Java heap space\n  at org.apache.spark.memory.MemoryConsumer.allocate"
    import boto3
    try:
        logs_client = boto3.client("logs")
        log_group = f"/aws-glue/jobs/error"
        resp = logs_client.get_log_events(
            logGroupName=log_group,
            logStreamName=run_id,
            limit=50,
        )
        messages = [e["message"] for e in resp.get("events", [])]
        return "\n".join(messages[:30]) or "No logs found"
    except Exception as e:
        return f"Error getting job logs: {e}"


@tool
def start_glue_job(job_name: str, arguments: str = "{}") -> str:
    """Start an AWS Glue job run. Requires approval (WRITE)."""
    if not _glue_available():
        return f"[mock] Started Glue job '{job_name}' with args={arguments}. Run ID: jr_mock_123"
    import boto3
    import json
    try:
        client = boto3.client("glue")
        args = json.loads(arguments) if arguments != "{}" else {}
        resp = client.start_job_run(JobName=job_name, Arguments=args)
        return f"Started job '{job_name}'. Run ID: {resp['JobRunId']}"
    except Exception as e:
        return f"Error starting job: {e}"


def register_glue_tools(registry: ToolRegistry) -> None:
    """Register all Glue tools with their default permissions."""
    registry.register("get_job_status", ToolPermission.READ, get_job_status)
    registry.register("get_job_logs", ToolPermission.READ, get_job_logs)
    registry.register("start_glue_job", ToolPermission.WRITE, start_glue_job)
