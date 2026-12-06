# Disk full from log growth

## Symptoms
Storage utilisation climbs toward 100% with high disk write throughput. Writes begin failing with no space left on device. Services crash or stop logging.

## Diagnosis
Use du to find the largest directories, usually /var/log or an application log folder. Check logrotate status and whether debug logging was enabled recently. Look for core dumps and temp files.

## Fix
Compress and archive old logs, then delete the oldest files. Fix logrotate with size and age limits. Turn debug logging off. Expand the volume if growth is legitimate.

## Rollback
If deleting logs breaks an audit requirement, restore from the archive bucket and extend the volume instead.

## Owner
Infrastructure Operations
