import hashlib
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

DB_PATH = Path(__file__).resolve().parents[2] / "logs" / "autopilot.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    prompt TEXT NOT NULL,
    tier INTEGER NOT NULL,
    routed_model TEXT NOT NULL,
    confidence REAL NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL,
    latency_s REAL NOT NULL,
    quality_score INTEGER,
    verifier_cost_usd REAL,
    escalated INTEGER NOT NULL DEFAULT 0,
    escalated_model TEXT,
    cost_delta_usd REAL
)
"""


class RequestLog(BaseModel):
    prompt: str
    tier: int
    routed_model: str
    confidence: float
    cost_usd: float
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0


class Database:
    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._run(SCHEMA)

    def _run(self, sql: str, params: tuple = ()) -> int | None:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            return conn.execute(sql, params).lastrowid

    def log_request(self, entry: RequestLog) -> int:
        digest = hashlib.sha256(entry.prompt.encode()).hexdigest()[:16]
        return self._run(
            "INSERT INTO requests (created_at, prompt_hash, prompt, tier, "
            "routed_model, confidence, input_tokens, output_tokens, cost_usd, "
            "latency_s) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                datetime.now(UTC).isoformat(),
                digest,
                entry.prompt,
                entry.tier,
                entry.routed_model,
                entry.confidence,
                entry.input_tokens,
                entry.output_tokens,
                entry.cost_usd,
                entry.latency_s,
            ),
        )

    def record_verification(
        self,
        request_id: int,
        score: int,
        escalated_model: str | None = None,
        cost_delta_usd: float | None = None,
        verifier_cost_usd: float = 0.0,
    ) -> None:
        self._run(
            "UPDATE requests SET quality_score=?, escalated=?, escalated_model=?, "
            "cost_delta_usd=?, verifier_cost_usd=? WHERE id=?",
            (
                score,
                int(escalated_model is not None),
                escalated_model,
                cost_delta_usd,
                verifier_cost_usd,
                request_id,
            ),
        )

    def fetch(self, request_id: int) -> dict:
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM requests WHERE id = ?", (request_id,)
            ).fetchone()
        return dict(row)

    def fetch_failures(self) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM requests WHERE escalated = 1").fetchall()
        return [dict(row) for row in rows]

    def fetch_all(self) -> pd.DataFrame:
        with closing(sqlite3.connect(self.path)) as conn:
            return pd.read_sql_query("SELECT * FROM requests", conn)