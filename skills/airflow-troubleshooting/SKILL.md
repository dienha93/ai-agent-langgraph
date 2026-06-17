---
name: airflow-troubleshooting
description: Diagnose Airflow DAG failures, OOM errors, timeout issues, and dependency problems. Use when investigating any Airflow issue.
---

## When to use this skill
Use when the user reports: DAG failed, task stuck, OOMKilled, timeout, dependency error.

## Investigation steps
1. Check DAG status with `check_dag_status(dag_id)`
2. Read task logs with `fs_read(path)` or `get_task_logs(dag_id, task_id)`
3. Look for these patterns:
   - `OOMKilled` → worker ran out of memory → increase worker memory or reduce batch size
   - `execution_timeout` → task too slow → increase timeout or optimize task
   - `upstream_failed` → parent task failed → fix parent first, then clear downstream
   - `zombie` → worker died → clear task and restart

## Common fixes
- OOM: increase `worker_resources.memory` in Airflow config
- Timeout: increase `execution_timeout` on the task
- Dependency: use `airflow tasks clear <dag_id> -t <task_id>` to retry
