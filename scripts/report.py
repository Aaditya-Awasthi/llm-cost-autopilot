from pathlib import Path

from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import load_routing_config
from autopilot.stats import compute_stats

routing = load_routing_config()
reference = load_registry()[routing.reference_model]
frame = Database().fetch_all()
if frame.empty:
    raise SystemExit("No requests logged yet.")

stats = compute_stats(frame, reference)
verified = frame[frame["quality_score"].notna()]
agreement = (
    (verified["quality_score"] >= routing.min_judge_score).mean()
    if len(verified)
    else None
)
latency = frame.groupby("routed_model")["latency_s"].agg(
    requests="count", median_s="median", p95_s=lambda s: s.quantile(0.95)
)

lines = [
    "# Load test report",
    "",
    f"- Requests: {stats.requests}",
    f"- Judged (verified): {stats.verified} ({stats.verified / stats.requests:.0%})",
    f"- Gross cost reduction vs always `{reference.model_id}`: {stats.gross_savings_pct:.1f}%",
    f"- Net cost reduction incl. verification: {stats.net_savings_pct:.1f}%",
]
if agreement is not None:
    lines.append(
        f"- Judge score >= {routing.min_judge_score}: {agreement:.0%} of judged requests"
        f" (mean {stats.mean_quality:.2f}/5)"
    )
    lines.append(f"- Escalation rate among judged: {stats.escalation_rate:.0%}")
lines += ["", "## Routing distribution"]
for name, count in stats.routing_distribution.items():
    lines.append(f"- {name}: {count} ({count / stats.requests:.0%})")
lines += ["", "## Latency by model (seconds)"]
for name, row in latency.iterrows():
    lines.append(
        f"- {name}: median {row['median_s']:.2f}, p95 {row['p95_s']:.2f}"
        f" ({int(row['requests'])} requests)"
    )
lines += [
    "",
    "Costs are estimated at list prices; free-tier usage is billed $0.",
    "Baseline assumes the strongest model would use the same token counts.",
]

Path("results").mkdir(exist_ok=True)
Path("results/load_test_report.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))