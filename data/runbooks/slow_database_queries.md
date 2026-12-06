# Slow database queries causing latency

## Symptoms
Application response time rises while CPU on app servers is normal. Database CPU and lock waits increase. Timeouts appear in application logs.

## Diagnosis
Enable the slow query log and find the worst queries. Run explain to check for missing indexes or full table scans. Check for long-running transactions and lock contention.

## Fix
Add the missing index or rewrite the query. Kill blocking transactions. Add a read replica for heavy reporting queries. Cache hot reads.

## Rollback
Drop a newly added index if it slows writes, and restore the previous query plan hints.

## Owner
Data Platform Team
