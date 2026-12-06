# Noisy neighbour resource contention

## Symptoms
Performance on one host degrades although its own workload is unchanged. CPU steal time is elevated and disk I/O latency is high. Other tenants on the same host may be heavy.

## Diagnosis
Check steal time in vmstat or hypervisor metrics. Compare the same instance type on other hosts. Review disk queue depth and throttling counters.

## Fix
Migrate the instance to a different host or move to a dedicated or larger instance class. Provision higher I/O limits for the volume.

## Rollback
If the new host performs worse, migrate back and open a case with the cloud provider.

## Owner
Platform Compute Team
