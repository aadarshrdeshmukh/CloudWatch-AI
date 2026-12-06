# Load balancer health check failure

## Symptoms
Targets are marked unhealthy and removed from rotation, shrinking capacity. Healthy servers become overloaded. Intermittent 502 and 503 errors appear.

## Diagnosis
Test the health endpoint directly from the load balancer subnet. Check security groups and the health check path, port and timeout. Look for slow startup or dependency failures behind the endpoint.

## Fix
Fix the health endpoint or dependency, adjust the timeout and thresholds, and allow the load balancer address in firewall rules. Re-register healthy targets.

## Rollback
Revert the health check configuration to the previous values if the change caused flapping.

## Owner
Network Reliability Team
