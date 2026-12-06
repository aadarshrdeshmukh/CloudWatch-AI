# TLS certificate expiry

## Symptoms
Clients fail with certificate expired or handshake errors. Health checks over HTTPS fail suddenly at a specific time. Traffic drops to zero for secure endpoints.

## Diagnosis
Check the certificate expiry date with openssl s_client. Verify the full chain and intermediate certificates. Confirm renewal automation and its logs.

## Fix
Renew or reissue the certificate and deploy it to the load balancer and servers. Reload the service. Add alerts 30 days before expiry.

## Rollback
If the new certificate has a bad chain, reinstall the previous valid chain if still unexpired and fix the bundle.

## Owner
Security Engineering
