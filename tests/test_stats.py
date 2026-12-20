import pandas as pd

from autopilot.registry import ModelConfig
from autopilot.stats import compute_stats

REFERENCE = ModelConfig(
    provider="groq",
    model_id="big",
    input_price_per_million=1.0,
    output_price_per_million=2.0,
    quality_tier="high",
)


def test_net_savings_subtract_verifier_cost():
    frame = pd.DataFrame(
        {
            "input_tokens": [1_000_000, 1_000_000],
            "output_tokens": [0, 0],
            "cost_usd": [0.0, 0.2],
            "verifier_cost_usd": [None, 0.3],
            "quality_score": [None, 5],
            "escalated": [0, 0],
            "routed_model": ["small", "medium"],
        }
    )
    stats = compute_stats(frame, REFERENCE)
    assert round(stats.gross_savings_pct) == 90  # (2.0 - 0.2) / 2.0
    assert round(stats.net_savings_pct) == 75  # (2.0 - 0.5) / 2.0
    assert stats.verified == 1