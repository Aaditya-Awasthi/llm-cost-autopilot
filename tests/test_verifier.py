import asyncio

from autopilot.client import Response
from autopilot.registry import load_registry
from autopilot.verifier import parse_score, verify


def fake_response(text):
    return Response(
        text=text,
        input_tokens=10,
        output_tokens=5,
        latency_s=0.1,
        cost_usd=0.001,
        model_id="fake",
    )


def test_parse_score():
    assert parse_score("Score: 4") == 4
    assert parse_score("no idea") is None
    assert parse_score("<think>step 2 of 3</think>5") == 5


def test_low_score_fails(monkeypatch):
    replies = iter([fake_response("reference"), fake_response("2")])
    monkeypatch.setattr(
        "autopilot.verifier.send_request", lambda prompt, config: next(replies)
    )
    large = load_registry()["groq-large"]
    result = asyncio.run(verify("q", fake_response("candidate"), large, large))
    assert result.score == 2
    assert not result.passed