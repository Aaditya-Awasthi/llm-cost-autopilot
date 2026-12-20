import pandas as pd
from pydantic import BaseModel

from autopilot.registry import ModelConfig


class Stats(BaseModel):
    requests: int
    routed_cost_usd: float
    verifier_cost_usd: float
    baseline_cost_usd: float
    gross_savings_pct: float
    net_savings_pct: float
    verified: int
    mean_quality: float | None
    escalation_rate: float
    routing_distribution: dict[str, int]


def baseline_costs(frame: pd.DataFrame, reference: ModelConfig) -> pd.Series:
    """What each request would have cost on the strongest model."""
    return (
        frame["input_tokens"] * reference.input_price_per_million
        + frame["output_tokens"] * reference.output_price_per_million
    ) / 1_000_000


def compute_stats(frame: pd.DataFrame, reference: ModelConfig) -> Stats:
    baseline = baseline_costs(frame, reference).sum()
    routed = frame["cost_usd"].sum()
    verifier = frame["verifier_cost_usd"].fillna(0).sum()
    verified = frame["quality_score"].notna()

    def savings(spend: float) -> float:
        return 0.0 if baseline == 0 else (baseline - spend) / baseline * 100

    return Stats(
        requests=len(frame),
        routed_cost_usd=float(routed),
        verifier_cost_usd=float(verifier),
        baseline_cost_usd=float(baseline),
        gross_savings_pct=savings(routed),
        net_savings_pct=savings(routed + verifier),
        verified=int(verified.sum()),
        mean_quality=(
            float(frame.loc[verified, "quality_score"].mean()) if verified.any() else None
        ),
        escalation_rate=(
            float(frame.loc[verified, "escalated"].mean()) if verified.any() else 0.0
        ),
        routing_distribution=frame["routed_model"].value_counts().to_dict(),
    )


def daily_costs(frame: pd.DataFrame, reference: ModelConfig) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "day": pd.to_datetime(frame["created_at"]).dt.date,
            "routed (incl. verification)": frame["cost_usd"]
            + frame["verifier_cost_usd"].fillna(0),
            "always strongest": baseline_costs(frame, reference),
        }
    )
    return table.groupby("day").sum()