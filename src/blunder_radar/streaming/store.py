"""SQLite store for live risk scores (read by the dashboard, written by the worker)."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS scores (
    game_id TEXT NOT NULL,
    ply INTEGER NOT NULL,
    ts REAL NOT NULL,
    fen TEXT NOT NULL,
    side TEXT NOT NULL,
    last_move TEXT,
    probability REAL NOT NULL,
    risk_band TEXT NOT NULL,
    summary TEXT,
    factors TEXT,
    hot_squares TEXT,
    PRIMARY KEY (game_id, ply)
);
CREATE INDEX IF NOT EXISTS idx_scores_game_ts ON scores (game_id, ts);
"""


class ScoreStore:
    def __init__(self, path: str | Path = "data/live_game_scores.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def insert(self, result: dict[str, Any]) -> None:
        """Upsert one scored event (idempotent per (game_id, ply))."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """INSERT OR REPLACE INTO scores
                   (game_id, ply, ts, fen, side, last_move, probability, risk_band,
                    summary, factors, hot_squares)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    result["game_id"], int(result["ply"]), result.get("ts", time.time()),
                    result["fen"], result["side_to_move"], result.get("last_move"),
                    float(result["probability"]), result["risk_band"], result.get("summary"),
                    json.dumps(result.get("factors", [])),
                    json.dumps(result.get("hot_squares", {})),
                ),
            )

    def games(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT game_id, COUNT(*) AS n, MAX(ts) AS last_ts FROM scores "
                "GROUP BY game_id ORDER BY last_ts DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def history(self, game_id: str, limit: int = 500) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM scores WHERE game_id = ? ORDER BY ply DESC LIMIT ?",
                (game_id, limit),
            ).fetchall()
        out = []
        for r in reversed(rows):
            d = dict(r)
            d["factors"] = json.loads(d["factors"] or "[]")
            d["hot_squares"] = json.loads(d["hot_squares"] or "{}")
            out.append(d)
        return out
