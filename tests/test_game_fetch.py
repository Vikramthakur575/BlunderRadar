import io
import json
import urllib.error

import pytest

from blunder_radar.serving.game_fetch import (
    GameFetchError,
    fetch_chesscom_games,
    fetch_lichess_games,
    fetch_user_games,
)


class _FakeResp:
    def __init__(self, payload: str):
        self._data = payload.encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_fetch_chesscom_games_orders_newest_first_and_filters(monkeypatch):
    archives = {
        "archives": [
            "https://api.chess.com/pub/player/hikaru/games/2026/11",
            "https://api.chess.com/pub/player/hikaru/games/2026/12",
        ]
    }
    dec_games = {
        "games": [
            {
                "url": "https://www.chess.com/game/1",
                "rules": "chess960",
                "time_class": "blitz",
                "pgn": "1. e4 e5 *",
            },
            {
                "url": "https://www.chess.com/game/2",
                "rules": "chess",
                "time_class": "rapid",
                "time_control": "600",
                "end_time": 1765324800,
                "white": {"username": "hikaru", "rating": 3200, "result": "win"},
                "black": {"username": "opp1", "rating": 3100, "result": "resigned"},
                "pgn": "1. e4 e5 *",
            },
            {
                "url": "https://www.chess.com/game/3",
                "rules": "chess",
                "time_class": "blitz",
                "time_control": "180",
                "end_time": 1765411200,
                "white": {"username": "opp2", "rating": 3050, "result": "agreed"},
                "black": {"username": "hikaru", "rating": 3250, "result": "agreed"},
                "pgn": "1. d4 d5 { [%eval 0.10] } *",
            },
        ]
    }

    def fake_urlopen(req, timeout=10.0):
        url = req.full_url
        if url.endswith("/archives"):
            return _FakeResp(json.dumps(archives))
        if url.endswith("/2026/12"):
            return _FakeResp(json.dumps(dec_games))
        return _FakeResp(json.dumps({"games": []}))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    all_games = fetch_chesscom_games("Hikaru", max_games=5)
    assert len(all_games) == 2
    assert all_games[0]["url"].endswith("/3")
    assert all_games[0]["result"] == "1/2-1/2"
    assert all_games[0]["has_evals"] is True
    assert all_games[1]["result"] == "1-0"

    blitz_only = fetch_user_games("chess.com", "Hikaru", max_games=5, time_class="blitz")
    assert len(blitz_only) == 1
    assert blitz_only[0]["time_class"] == "blitz"


def test_fetch_lichess_games_parses_ndjson(monkeypatch):
    ndjson = "\n".join([
        json.dumps({
            "id": "abc123",
            "variant": "standard",
            "speed": "blitz",
            "clock": {"initial": 180, "increment": 2},
            "lastMoveAt": 1765411200000,
            "winner": "white",
            "players": {
                "white": {"user": {"name": "DrNykterstein"}, "rating": 3200},
                "black": {"user": {"name": "Challenger"}, "rating": 3000},
            },
            "pgn": "1. e4 { [%clk 0:03:00] } 1... e5 *",
        }),
        json.dumps({
            "id": "skip960",
            "variant": "chess960",
            "pgn": "1. e4 *",
        }),
    ])

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=10.0: _FakeResp(ndjson),
    )

    games = fetch_lichess_games("DrNykterstein", max_games=5)
    assert len(games) == 1
    assert games[0]["platform"] == "lichess"
    assert games[0]["url"] == "https://lichess.org/abc123"
    assert games[0]["time_control"] == "180+2"
    assert games[0]["result"] == "1-0"


def test_fetch_user_games_error_cases(monkeypatch):
    with pytest.raises(GameFetchError, match="username"):
        fetch_chesscom_games("   ")

    with pytest.raises(GameFetchError, match="Unsupported platform"):
        fetch_user_games("fics", "user")

    def raise_404(req, timeout=10.0):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO())

    monkeypatch.setattr("urllib.request.urlopen", raise_404)
    with pytest.raises(GameFetchError, match="not found"):
        fetch_chesscom_games("nobody_here_123")
