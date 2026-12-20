import pandas as pd

from autopilot.db import Database, RequestLog
from autopilot.feedback import export_failures


def test_failure_becomes_next_tier_example_once(tmp_path):
    db = Database(tmp_path / "test.db")
    request_id = db.log_request(
        RequestLog(
            prompt="Plan a migration",
            tier=1,
            routed_model="local-small",
            confidence=0.9,
            cost_usd=0.0,
            latency_s=1.0,
        )
    )
    db.record_verification(
        request_id, 2, escalated_model="groq-large", cost_delta_usd=0.01
    )

    path = tmp_path / "feedback.csv"
    assert export_failures(db, path, set()) == 1
    assert export_failures(db, path, set()) == 0  # no duplicates
    assert pd.read_csv(path).iloc[0]["tier"] == 2