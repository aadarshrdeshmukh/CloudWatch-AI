# JVM memory leak

## Symptoms
Heap usage climbs steadily after each garbage collection and never returns to baseline. Full GC pauses grow longer. Memory utilisation ramps over hours until the process is killed.

## Diagnosis
Capture a heap dump with jmap and analyse retained objects in a heap analyser. Check GC logs for increasing old-generation occupancy. Look for unbounded caches or listeners that are never removed.

## Fix
Schedule a rolling restart of the affected service to release memory. File a bug with the heap dump attached. Set an explicit max heap and enable heap-dump-on-OOM.

## Rollback
If the restart does not clear memory, roll back to the last known good build that did not leak.

## Owner
Application Reliability Team
