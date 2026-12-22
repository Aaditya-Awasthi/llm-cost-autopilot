import numpy as np
from fastapi.testclient import TestClient

from autopilot.api import create_app
from autopilot.client import Response
from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import Router, load_routing_config
from autopilot.service import Autopilot
from autopilot.verifier import Verification

BODY = {"messages": [{"role": "user", "content": "Summarize Git in one line."}]}
HEADERS = {"X-Admin-Key": "secret"}

class FakeClassifier:
    classes_ = np.array([1, 2, 3])

    def predict_proba(self, prompts):
        return np.array([[0.1, 0.8, 0.1]])


def fake_response(text):
    return Response(
        text=text,
        input_tokens=10,
        output_tokens=5,
        latency_s=0.1,
        cost_usd=0.001,
        model_id="fake",
    )


def make_client(tmp_path, sample_rate):
    router = Router(FakeClassifier(), load_routing_config())
    service = Autopilot(
        router, load_registry(), Database(tmp_path / "test.db"), sample_rate=sample_rate
    )
    return TestClient(create_app(service)), service


def test_completion_returns_answer_and_routing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "autopilot.service.send_request", lambda prompt, config: fake_response("hello")
    )
    client, service = make_client(tmp_path, sample_rate=0.0)

    reply = client.post("/v1/completions", json=BODY)

    assert reply.status_code == 200
    data = reply.json()
    assert data["choices"][0]["message"]["content"] == "hello"
    assert data["autopilot"]["model"] == "groq-medium"
    assert data["autopilot"]["verification_queued"] is False
    row = service.db.fetch(data["autopilot"]["request_id"])
    assert row["routed_model"] == "groq-medium"


def test_background_verification_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "autopilot.service.send_request", lambda prompt, config: fake_response("hello")
    )

    async def fake_verify(*args, **kwargs):
        return Verification(
            score=5,
            passed=True,
            reference_model="x",
            reference_text="ref",
            reference_cost_usd=0.01,
            verifier_cost_usd=0.02,
        )

    monkeypatch.setattr("autopilot.service.verify", fake_verify)
    client, service = make_client(tmp_path, sample_rate=1.0)

    data = client.post("/v1/completions", json=BODY).json()

    assert data["autopilot"]["verification_queued"] is True
    row = service.db.fetch(data["autopilot"]["request_id"])
    assert row["quality_score"] == 5


def test_empty_messages_are_rejected(tmp_path):
    client, _ = make_client(tmp_path, sample_rate=0.0)
    assert client.post("/v1/completions", json={"messages": []}).status_code == 422


def test_models_endpoint_lists_registry(tmp_path):
    client, _ = make_client(tmp_path, sample_rate=0.0)
    names = [m["name"] for m in client.get("/v1/models").json()["models"]]
    assert "groq-large" in names



def test_routing_update_changes_model(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_ADMIN_KEY", "secret")
    monkeypatch.setattr(
        "autopilot.service.send_request", lambda prompt, config: fake_response("hi")
    )
    client, _ = make_client(tmp_path, sample_rate=0.0)

    reply = client.put(
        "/v1/routing-config", json={"tiers": {"2": "groq-large"}}, headers=HEADERS
    )
    assert reply.status_code == 200

    data = client.post("/v1/completions", json=BODY).json()
    assert data["autopilot"]["model"] == "groq-large"


def test_wrong_admin_key_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_ADMIN_KEY", "secret")
    client, _ = make_client(tmp_path, sample_rate=0.0)
    reply = client.put(
        "/v1/routing-config", json={"min_confidence": 0.5}, headers={"X-Admin-Key": "no"}
    )
    assert reply.status_code == 403


def test_unknown_model_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_ADMIN_KEY", "secret")
    client, _ = make_client(tmp_path, sample_rate=0.0)
    reply = client.put(
        "/v1/routing-config", json={"tiers": {"1": "does-not-exist"}}, headers=HEADERS
    )
    assert reply.status_code == 422


def test_stats_counts_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "autopilot.service.send_request", lambda prompt, config: fake_response("hi")
    )
    client, _ = make_client(tmp_path, sample_rate=0.0)
    client.post("/v1/completions", json=BODY)
    assert client.get("/v1/stats").json()["requests"] == 1