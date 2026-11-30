import chess
import pytest

from blunder_radar.serving.scorer import BlunderScorer
from blunder_radar.streaming.kafka_io import run_in_memory
from blunder_radar.streaming.lichess import TvFeedNormalizer
from blunder_radar.streaming.replay import pgn_to_events
from blunder_radar.streaming.store import ScoreStore
from blunder_radar.streaming.worker import ScoringWorker

PGN = """[Event "t"]
[Site "https://lichess.org/abcd1234"]
[WhiteElo "1500"]
[BlackElo "1600"]
[TimeControl "180+2"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:55] }
2... Nc6 { [%clk 0:02:58] } 3. Bb5 { [%clk 0:02:50] } 3... a6 { [%clk 0:02:50] } *
"""


@pytest.fixture()
def worker(tiny_bundle, tmp_path):
    return ScoringWorker(BlunderScorer(tiny_bundle), ScoreStore(tmp_path / "s.db"))


def test_replay_emits_start_plus_one_event_per_move():
    events = list(pgn_to_events(PGN))
    assert len(events) == 7
    assert events[0]["fen"] == chess.STARTING_FEN and events[0]["game_id"] == "abcd1234"
    assert events[-1]["last_move"] == "a7a6"


def test_replay_tracks_clocks_per_side():
    events = list(pgn_to_events(PGN))
    assert events[1]["white_clock"] == 180.0
    assert events[3]["white_clock"] == 175.0 and events[3]["black_clock"] == 180.0
    assert events[4]["black_clock"] == 178.0 and events[4]["white_clock"] == 175.0


def test_worker_scores_and_stores(worker):
    results = list(run_in_memory(pgn_to_events(PGN), worker))
    assert len(results) == 7
    hist = worker.store.history("abcd1234")
    assert [h["ply"] for h in hist] == list(range(1, 8))
    assert all(0 <= h["probability"] <= 1 for h in hist)


def test_store_is_idempotent_per_game_and_ply(worker):
    list(run_in_memory(pgn_to_events(PGN), worker))
    list(run_in_memory(pgn_to_events(PGN), worker))
    assert len(worker.store.history("abcd1234")) == 7


def test_worker_skips_malformed_events(worker):
    assert worker.handle({"game_id": "x"}) is None
    assert worker.handle({"game_id": "x", "fen": "not a fen"}) is None
    mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    assert worker.handle({"game_id": "x", "fen": mate}) is None


def test_worker_learns_time_spent_between_moves(worker):
    base = {"game_id": "t", "white_rating": 1500, "black_rating": 1500, "increment": 0}
    fen_w = chess.STARTING_FEN
    worker.handle({**base, "fen": fen_w, "white_clock": 100, "black_clock": 100, "ply": 1})
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    r = worker.handle({**base, "fen": board.fen(), "white_clock": 90, "black_clock": 95, "ply": 3})
    assert r is not None  # white spent 10s on its previous move (100 -> 90)


def test_tv_feed_normalizer_maps_messages():
    n = TvFeedNormalizer()
    first = n.feed({"t": "featured", "d": {
        "id": "xyz98765",
        "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
        "players": [{"color": "white", "rating": 2500}, {"color": "black", "rating": 2450}],
    }})
    assert first["game_id"] == "xyz98765" and first["white_rating"] == 2500
    move = n.feed({"t": "fen", "d": {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b",
                                     "lm": "e2e4", "wc": 298, "bc": 300}})
    assert move["last_move"] == "e2e4" and move["white_clock"] == 298
    assert n.feed({"t": "other", "d": {}}) is None


def test_worker_accepts_partial_tv_fen(worker):
    ev = TvFeedNormalizer()
    ev.feed({"t": "featured", "d": {"id": "tv1", "players": []}})
    e = ev.feed({"t": "fen", "d": {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b",
                                   "lm": "e2e4", "wc": 298, "bc": 300}})
    assert worker.handle(e) is not None
