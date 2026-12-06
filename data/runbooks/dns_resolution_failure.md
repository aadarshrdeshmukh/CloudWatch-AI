# DNS resolution failure

## Symptoms
Services cannot reach each other by name and log unknown host errors. Errors are intermittent and appear across many servers at once while IP connectivity works.

## Diagnosis
Test with dig and nslookup against the configured resolver. Check resolver health and rate limits and the TTL of recent records. Compare with a public resolver.

## Fix
Restart or fail over the resolver. Correct the bad record. Add a local caching resolver on hosts and a secondary resolver.

## Rollback
Restore the previous DNS zone file or record version if a recent change caused the outage.

## Owner
Network Reliability Team
