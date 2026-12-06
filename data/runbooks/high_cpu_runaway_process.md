# High CPU from a runaway process

## Symptoms
CPU utilisation stays above 90% for 10+ minutes while request volume is flat. Load average far exceeds core count. Response time rises gradually.

## Diagnosis
Run top or pidstat to find the process using the most CPU. Check whether it started after a deploy or cron job. Compare request rate to CPU to rule out a real traffic increase.

## Fix
Kill or restart the offending process. If it is a stuck worker thread, restart the service gracefully. If CPU is high because of genuine traffic, add capacity by scaling out one instance.

## Rollback
If restarting the service worsens errors, revert to the previous release and re-enable the process with a CPU limit (cgroup quota).

## Owner
Platform Compute Team
