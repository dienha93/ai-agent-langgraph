# AWS Glue Troubleshooting Guide

## Common Job Failures

### OutOfMemoryError
- Cause: Driver or executor runs out of memory
- Fix: Increase `--conf spark.driver.memory` or add more DPUs
- Check: Look for "java.lang.OutOfMemoryError" in CloudWatch logs

### Schema Mismatch
- Cause: Source data schema changed, Glue catalog outdated
- Fix: Re-run crawler or update table schema manually
- Check: Compare `aws glue get-table` output with actual data

### Connection Timeout
- Cause: VPC/security group blocks access to data source
- Fix: Verify security group rules and VPC endpoints
- Check: Test connectivity from Glue development endpoint

## Common Commands
- Get job run status: `aws glue get-job-run --job-name <name> --run-id <id>`
- Get error logs: Check CloudWatch `/aws-glue/jobs/error`
- Start job: `aws glue start-job-run --job-name <name>`
