# Linux OOM killer terminating processes

## Symptoms
Processes disappear without a clean shutdown. Kernel logs show out of memory and killed process messages. Memory and swap usage sit near 100% before the event.

## Diagnosis
Read dmesg for the OOM events and the process chosen. Review memory limits for containers and the memory trend before the kill. Identify which workload grew.

## Fix
Raise the memory limit or move the service to a larger instance. Fix the memory-hungry workload. Add swap only as a short-term measure and alert at 85% memory.

## Rollback
Return to the previous instance size or limits if the new settings cause node pressure.

## Owner
Platform Compute Team
