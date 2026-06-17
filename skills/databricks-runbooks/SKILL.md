---
name: databricks-runbooks
description: Diagnose Databricks job failures, cluster issues, and notebook errors. Use when investigating Databricks problems.
---

## When to use this skill
Use when the user reports: Databricks job failed, cluster won't start, notebook timeout, library conflict.

## Investigation steps
1. Get job run status with `get_job_status(run_id)`
2. Get cluster info with `get_cluster_info(cluster_id)`
3. Look for these patterns:
   - `CLUSTER_TERMINATED` → cluster auto-terminated → check auto-termination settings
   - `OOMKilled` → increase cluster memory or use larger instance type
   - `Library conflict` → pin library versions in cluster config

## Common fixes
- Cluster start failure: try different instance type or request quota increase
- Timeout: increase job timeout in job settings
- Library conflict: use job-scoped libraries instead of cluster libraries
