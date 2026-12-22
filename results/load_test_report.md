# Load test report

- Requests: 199
- Judged (verified): 3 (2%)
- Gross cost reduction vs always `openai/gpt-oss-120b`: 8.8%
- Net cost reduction incl. verification: 7.8%
- Judge score >= 4: 67% of judged requests (mean 3.67/5)
- Escalation rate among judged: 33%

## Routing distribution
- groq-large: 99 (50%)
- local-small: 56 (28%)
- groq-medium: 44 (22%)

## Latency by model (seconds)
- groq-large: median 3.52, p95 11.14 (99 requests)
- groq-medium: median 1.19, p95 2.60 (44 requests)
- local-small: median 0.67, p95 2.78 (56 requests)

Costs are estimated at list prices; free-tier usage is billed $0.
Baseline assumes the strongest model would use the same token counts.