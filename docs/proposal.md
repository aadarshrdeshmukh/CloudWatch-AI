# Intelligent Cloud Monitoring Proposal

## 1. Problem
CloudWatch AI monitors 5,000 servers for 200 customers. Each server emits 6 metrics every 5 minutes, which is 30,000 readings per cycle and 8.64 million per day. Unexpected spikes in CPU, memory, network, storage or response time sometimes cause application failures. Fixed thresholds and manual dashboards cannot keep up at this volume and miss subtle or gradual faults.

## 2. How monitoring data is collected and how ML finds unusual patterns
Lightweight agents on each server (or the cloud provider's metrics API) sample CPU, memory, network, storage and response time every five minutes and ship them to a central time-series store. ML learns what normal looks like for each server, including daily and weekly cycles, and flags readings that deviate from it. This adapts to each server, which a single fixed threshold cannot.

## 3. Proposed solution
1. **Detect:** per-server baselines and three detectors (thresholds, Isolation Forest, Autoencoder).
2. **Explain:** an LLM (Groq) turns each anomaly into a short incident report with severity, likely cause and action.
3. **Retrieve:** RAG finds the matching runbook so responders get the documented fix.
4. **Decide:** an agent chooses ignore, alert, ticket or propose scale-up. Scaling needs human approval.
5. **Protect:** guardrails block prompt injection and unsafe output; every LLM call is logged.

## 4. Model comparison (Isolation Forest and Autoencoder explained)
- **Isolation Forest:** builds random trees that split the data. Rare points are isolated in fewer splits, so a short path means "anomalous". It needs no labels and is fast, but it treats each row independently and can miss slow ramps.
- **Autoencoder:** a neural network trained only on normal data to compress and rebuild its input. On abnormal input the rebuild is poor, and a large reconstruction error signals an anomaly. It can learn relationships between metrics.
- Measured results on the synthetic holdout are in `outputs/detection_comparison.md`; they are not production figures.

## 5. Automated alerts
Alerts shorten the time to detect and respond (MTTD, MTTR). Severity, a plain-English summary and the runbook fix are attached, so the on-call engineer starts with context. Rate limiting avoids alert storms. Repeat incidents on one server escalate to a ticket.

## 6. Predictive scaling (proposed production phase)
The demo implements incident-driven, approval-gated scaling. In production, add a seasonal forecast of utilisation per customer (for example, the same hour in previous weeks plus recent trend). When forecast load exceeds ~75% of capacity, scale out ahead of the peak; when it stays below ~30%, scale in. This prevents capacity-driven failures and avoids paying for idle servers. Cooldowns and min/max limits prevent flapping.

## 7. Risks and guardrails
| Risk | Mitigation |
|---|---|
| False positives cause alert fatigue | Threshold tuning on validation data, severity gating, rate limiting |
| LLM hallucination | Answers limited to retrieved runbooks with citations; "not found" otherwise |
| Prompt injection via log text | Input sanitization and injection detection before any LLM call |
| Unsafe automation | Human approval for scaling, max delta per action, output validation |
| Data privacy | PII masking in logs; only metrics and runbooks sent to the LLM |
| LLM outage or rate limits | Retry with backoff, rule-based fallback summaries |

## 8. Rollout plan
1. Shadow mode on a few customers: detect and explain, no actions.
2. Alerts and tickets enabled with human review.
3. Approval-gated scaling.
4. Predictive scaling after forecast accuracy is proven.

## 9. Success KPIs
MTTD, MTTR, false-alert rate, incidents prevented, infrastructure cost saved, and operator trust (share of AI suggestions accepted).
