import asyncio

import numpy as np

from autopilot.client import Response
from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import Router, load_routing_config
from autopilot.service import Autopilot
from autopilot.verifier import Verification


class FakeClassifier:
    classes_ = np.array([1, 2, 3])

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict_proba(self, prompts):
        return np.array([self.probabilities])


def fake_response(text):
    return Response(
        text=text,
        input_tokens=10,
        output_tokens=5,
        latency_s=0.1,
        cost_usd=0.001,
        model_id="fake",
    )


def make_service(tmp_path, probabilities):
    router = Router(FakeClassifier(probabilities), load_routing_config())
    return Autopilot(router, load_registry(), Database(tmp_path / "test.db"))


def test_failed_verification_is_escalated_and_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "autopilot.service.send_request", lambda prompt, config: fake_response("cheap")
    )

    async def fake_verify(*args, **kwargs):
        return Verification(
            score=2,
            passed=False,
            reference_model="x",
            reference_text="better",
            reference_cost_usd=0.01,
            verifier_cost_usd=0.02,
        )

    monkeypatch.setattr("autopilot.service.verify", fake_verify)

    service = make_service(tmp_path, [0.1, 0.8, 0.1])
    request_id, response, decision = service.answer("hello")
    verification = asyncio.run(service.check(request_id, "hello", response, decision))

    row = service.db.fetch(request_id)
    assert row["quality_score"] == 2
    assert row["escalated"] == 1
    assert row["escalated_model"] == "groq-large"
    assert round(row["cost_delta_usd"], 3) == 0.009
    assert verification.reference_text == "better"


def test_top_tier_is_never_verified(tmp_path):
    service = make_service(tmp_path, [0.1, 0.1, 0.8])
    decision = service.router.route("hard prompt")
    assert decision.chosen_model == "groq-large"
    assert not service.should_verify(decision)