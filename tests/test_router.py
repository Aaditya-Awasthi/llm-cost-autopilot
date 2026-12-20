import numpy as np

from autopilot.router import Router, load_routing_config


class FakeClassifier:
    classes_ = np.array([1, 2, 3])

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict_proba(self, prompts):
        return np.array([self.probabilities])


def make_router(probabilities):
    return Router(FakeClassifier(probabilities), load_routing_config())


def test_routes_to_predicted_tier():
    decision = make_router([0.1, 0.8, 0.1]).route("anything")
    assert decision.tier == 2
    assert decision.chosen_model == "groq-medium"


def test_low_confidence_escalates_to_fallback():
    decision = make_router([0.4, 0.35, 0.25]).route("anything")
    assert decision.tier == 3
    assert "low confidence" in decision.reason