# Autoscaling misconfiguration

## Symptoms
The fleet does not grow under load, or it flaps between scaling up and down. Cost spikes from over-provisioning or users see slowdowns from under-provisioning.

## Diagnosis
Review the scaling policy thresholds, cooldown and warm-up periods. Check the metric used for scaling and whether it is reported on time. Look at min and max instance limits.

## Fix
Set a sensible cooldown and scale on a smoothed metric. Raise the maximum limit if it was reached. Use scheduled scaling for predictable daily peaks.

## Rollback
Restore the last saved scaling policy version and set capacity manually until tuned.

## Owner
Cloud Cost and Capacity Team
