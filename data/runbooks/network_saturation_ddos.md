# Network saturation or DDoS

## Symptoms
Network throughput jumps to several times normal and stays there. Connection counts spike, latency rises, and legitimate requests time out. Many requests come from a small set of sources or unusual regions.

## Diagnosis
Inspect flow logs and top talkers by source address and path. Compare against marketing events to rule out legitimate traffic. Check WAF and load balancer metrics.

## Fix
Enable rate limiting and WAF rules to block abusive sources. Turn on the DDoS protection service. If traffic is legitimate, scale out and raise bandwidth limits.

## Rollback
If rules block real users, relax them gradually and allow-list known partner ranges.

## Owner
Network Security Team
