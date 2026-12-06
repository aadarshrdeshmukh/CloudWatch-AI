# Database connection pool exhaustion

## Symptoms
Requests hang waiting for a connection and then time out. The connection count on the database equals the pool maximum. Application CPU is low while latency is high.

## Diagnosis
Check pool metrics for active, idle and waiting connections. Look for connections that are not returned, often from missing close calls or long transactions.

## Fix
Fix the leak by closing connections in finally blocks or using a context manager. Raise pool size cautiously and set connection timeouts. Add a pooler such as PgBouncer.

## Rollback
Restart the application to reset the pool if needed, and reduce the pool size to the previous value if the database is overloaded.

## Owner
Application Reliability Team
