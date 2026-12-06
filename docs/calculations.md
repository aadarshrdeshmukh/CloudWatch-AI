# Fleet data-volume calculations

Production planning: **5,000 servers**, **200 customers**, **6 metrics per server**, one reading every **5 minutes**, **1 year** of history.

| Quantity | Working | Result |
|---|---|---|
| Metrics per reading cycle (all servers) | 5,000 x 6 = 30,000 | **30,000** |
| Reading cycles per server in 24 h | (24 x 60) / 5 = 288 | **288** |
| Metric readings per day (all servers) | 30,000 x 288 = 8,640,000 | **8,640,000** |
| Metric readings per server per day | 6 x 288 = 1,728 | 1,728 |
| Metric readings per 365-day year | 8,640,000 x 365 = 3,153,600,000 | 3,153,600,000 |
| Average servers per customer | 5,000 / 200 = 25 | 25 |

Implication: ~8.6 million readings/day (~3.15 billion/year) is too large to scan by hand or with
static dashboards, so detection must be automated and storage should use a time-series database with downsampling.

The demo uses a smaller synthetic fleet (50 servers x 30 days = 432,000 rows) and extrapolates these numbers.
