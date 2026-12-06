# 5-minute panel demo

Setup: `make data && make train && make test`, then `make app` (mock mode works with no key; add GROQ_API_KEY to `.env` for live Groq).

1. **Fleet Overview (45 s).** Point at 30,000 metrics per cycle, 288 cycles per day, 8,640,000 readings per day. Say the demo fleet is synthetic: 50 servers.
2. **Anomaly Explorer (45 s).** Pick a server and CPU. Black x = true anomalies; coloured dots = each detector. Note thresholds miss subtle ramps.
3. **Model Evaluation (45 s).** Show measured table next to reference benchmark. State plainly these are synthetic-holdout numbers.
4. **Incident Assistant (60 s).** Choose a flagged reading, click Explain incident: severity, cause, action, then runbook guidance with citations. Mention mock vs live.
5. **Agent Actions (75 s).** Run "CPU spike": trace shows triage, tools, decision, then "awaiting approval". Click Approve scaling. Then run "False positive": agent ignores it.
6. **Safety and Observability (30 s).** Click Inject malicious log line: blocked. Show latency, tokens and cost log.

Likely questions: why Groq (fast hosted open models); why TF-IDF not embeddings (Groq has no embeddings endpoint; offline, no model download; swap point documented); why scaling is approval-gated (safety).
