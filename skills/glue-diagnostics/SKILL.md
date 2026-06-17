---
name: glue-diagnostics
description: Diagnose AWS Glue job failures including OOM, schema mismatch, and connection issues. Use when investigating Glue job problems.
---

## When to use this skill
Use when the user reports: Glue job failed, OutOfMemoryError, schema mismatch, connection timeout.

## Investigation steps
1. Get job run status with `get_job_run_status(job_name, run_id)`
2. Check CloudWatch logs at `/aws-glue/jobs/error`
3. Look for these patterns:
   - `OutOfMemoryError` → increase DPUs or optimize Spark config
   - `Schema mismatch` → re-run crawler or update table schema
   - `Connection timeout` → check VPC/security group rules

## Common fixes
- OOM: increase DPUs from 2 to 10 in job config
- Schema: `aws glue start-crawler --name <crawler-name>`
- Connection: verify security group allows outbound to data source
