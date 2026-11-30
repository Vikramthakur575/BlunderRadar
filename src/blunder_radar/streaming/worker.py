"""
Scoring worker: consumes normalised move events and produces risk scores.

Event schema (one event per move played; `fen` is the position AFTER that move, i.e. the
position the next player is about to move in):
  {game_id, ply?, fen, last_move?, white_rating, black_rating,
   white_clock, black_clock, increment}
Clocks are seconds remaining for each side right now.

The worker is transport-agnostic: Kafka, an in-memory bus or a test can all call handle().
"""

from __future__ import annotations

import time
from typing import Any

import chess

from blunder_radar.serving.scorer import BlunderScorer, ply_from_board
from blunder_radar.streaming.store import ScoreStore


class ScoringWorker:
    def __init__(self, scorer: BlunderScorer, store: ScoreStore | None = None) -> None:
        self.scorer = scorer
        self.store = store
        # game_id -> side -> the clock that side had when it was last to move
        self._last_clock_before: dict[str, dict[str, float]] = {}

    def handle(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """Score the side to move in this event's position. Returns None for bad events."""
        fen = event.get("fen")
        game_id = str(event.get("game_id", "unknown"))
        if not fen:
            return None
        try:
            board = chess.Board(fen)
        except ValueError:
            return None
        if not board.is_valid() or not any(board.legal_moves):
            return None

        side = "white" if board.turn == chess.WHITE else "black"
        rating = event.get(f"{side}_rating", 1500) or 1500
        opp_rating = event.get(f"{'black' if side == 'white' else 'white'}_rating", 1500) or 1500
        clock = event.get(f"{side}_clock")
        inc = float(event.get("increment", 0) or 0)

        prev_spent = None
        history = self._last_clock_before.setdefault(game_id, {})
        if clock is not None:
            previous = history.get(side)
            if previous is not None:
                prev_spent = max(0.0, previous + inc - float(clock))
            history[side] = float(clock)

        ply = event.get("ply")
        if ply is None:
            ply = ply_from_board(board)

        result = self.scorer.score(
            fen,
            mover_rating=float(rating),
            opponent_rating=float(opp_rating),
            clock_seconds=None if clock is None else float(clock),
            increment_seconds=inc,
            prev_move_time_spent=prev_spent,
            ply=int(ply),
            top_k=4,
        )
        result.update(
            {"game_id": game_id, "ply": int(ply), "fen": fen,
             "last_move": event.get("last_move"), "ts": event.get("ts", time.time())}
        )
        if self.store is not None:
            self.store.insert(result)
        return result
