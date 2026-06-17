# Databricks Troubleshooting Guide

## Common Job Failures

### Cluster Start Failure
- Cause: Instance type unavailable, quota exceeded, or init script error
- Fix: Try different instance type, request quota increase, or fix init script
- Check: Cluster event log for specific error message

### Notebook Timeout
- Cause: Job exceeds configured timeout or cluster auto-terminates
- Fix: Increase job timeout or disable auto-termination for long jobs
- Check: Job run output for timeout message

### Library Conflict
- Cause: Incompatible library versions on cluster
- Fix: Pin library versions in cluster config or use job-scoped libraries
- Check: `%pip list` in notebook to see installed versions

## Common API Calls
- Get job status: `GET /api/2.1/jobs/runs/get?run_id=<id>`
- Get cluster info: `GET /api/2.0/clusters/get?cluster_id=<id>`
- Restart cluster: `POST /api/2.0/clusters/restart`
