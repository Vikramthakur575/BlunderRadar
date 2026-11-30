"""Turn a PGN into live-style move events so the whole stack can be demoed offline."""

from __future__ import annotations

import io
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from blunder_radar.data.eval_utils import extract_clock_seconds
from blunder_radar.data.stream_parser import extract_increment_seconds


def pgn_to_events(pgn_text: str, game_id: str | None = None) -> Iterator[dict[str, Any]]:
    """Yield one event per move: the position after the move plus both clocks."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return
    h = game.headers
    gid = game_id or h.get("Site", "replay").rsplit("/", 1)[-1] or "replay"
    inc = extract_increment_seconds(h.get("TimeControl", ""))

    def elo(key: str) -> int:
        try:
            return int(h.get(key, 1500))
        except ValueError:
            return 1500

    white_elo, black_elo = elo("WhiteElo"), elo("BlackElo")
    base = None
    tc = h.get("TimeControl", "")
    if "+" in tc:
        try:
            base = float(tc.split("+")[0])
        except ValueError:
            base = None
    clocks = {chess.WHITE: base, chess.BLACK: base}

    board = game.board()
    node = game
    ply = 0
    # the starting position, before any move, is also a scorable position
    yield _event(gid, 0, board, None, white_elo, black_elo, clocks, inc)
    while node.variations:
        nxt = node.variation(0)
        ply += 1
        mover = board.turn
        clk = extract_clock_seconds(nxt)
        if clk is not None:
            clocks[mover] = clk
        san_uci = nxt.move.uci()
        board.push(nxt.move)
        node = nxt
        yield _event(gid, ply, board, san_uci, white_elo, black_elo, clocks, inc)


def _event(gid, ply, board, last_move, w_elo, b_elo, clocks, inc) -> dict[str, Any]:
    return {
        "game_id": gid,
        "ply": ply + 1,  # ply number of the NEXT move, i.e. the one being scored
        "fen": board.fen(),
        "last_move": last_move,
        "white_rating": w_elo,
        "black_rating": b_elo,
        "white_clock": clocks[chess.WHITE],
        "black_clock": clocks[chess.BLACK],
        "increment": inc,
    }


def replay(
    pgn_path: str | Path, speed_seconds: float = 0.0, game_id: str | None = None
) -> Iterator[dict[str, Any]]:
    """Yield events from a PGN file, sleeping `speed_seconds` between moves."""
    text = Path(pgn_path).read_text(encoding="utf-8")
    for event in pgn_to_events(text, game_id):
        yield event
        if speed_seconds > 0:
            time.sleep(speed_seconds)
