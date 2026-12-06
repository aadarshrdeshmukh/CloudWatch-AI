# Failed deployment and rollback

## Symptoms
Errors and latency jump right after a release. Several servers show new error signatures and failing health checks. Metrics return to normal on servers still running the old version.

## Diagnosis
Compare the release time with the start of the incident. Check canary and error-rate dashboards. Review the change list and configuration diffs.

## Fix
Stop the rollout and roll back to the previous stable version using the deployment tool. Confirm health checks pass. Open a post-incident review.

## Rollback
Rollback is the fix itself. If the database schema changed, run the down migration before redeploying the old build.

## Owner
Release Engineering
