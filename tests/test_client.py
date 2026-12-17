from autopilot.client import calculate_cost
from autopilot.registry import load_registry


def test_cost_uses_both_prices():
    config = load_registry()["groq-large"]
    cost = calculate_cost(config, 1_000_000, 1_000_000)
    assert round(cost, 2) == 0.75