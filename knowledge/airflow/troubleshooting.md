# Airflow Troubleshooting Guide

## Common DAG Failures

### Task Timeout
- Cause: Task exceeds `execution_timeout` setting
- Fix: Increase timeout or optimize task logic
- Check: `airflow tasks list <dag_id>` to see task configs

### OOM (Out of Memory)
- Cause: Worker pod/container exceeds memory limit
- Fix: Increase `worker_resources.memory` or optimize data processing
- Check: Look for "OOMKilled" in task logs

### Dependency Failure
- Cause: Upstream task failed, downstream tasks skipped
- Fix: Resolve upstream task first, then clear downstream
- Command: `airflow tasks clear <dag_id> -t <task_id> -d`

## Common Commands
- Check DAG status: `airflow dags list`
- Get task logs: `airflow tasks logs <dag_id> <task_id> <execution_date>`
- Trigger DAG: `airflow dags trigger <dag_id>`
- Clear task: `airflow tasks clear <dag_id> -t <task_id>`
