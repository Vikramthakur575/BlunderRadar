from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def test_dashboard_runs_and_analyzes_a_game(tiny_bundle_path, monkeypatch):
    monkeypatch.setenv("BLUNDER_RADAR_MODEL", tiny_bundle_path)
    path = Path(__file__).resolve().parents[1] / "src/blunder_radar/app/dashboard.py"
    at = streamlit_testing.AppTest.from_file(str(path), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()  # "Analyze game"
    assert not at.exception
    assert len(at.session_state["moves"]) == 20


def test_dashboard_reports_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("BLUNDER_RADAR_MODEL", str(tmp_path / "nope.joblib"))
    path = Path(__file__).resolve().parents[1] / "src/blunder_radar/app/dashboard.py"
    at = streamlit_testing.AppTest.from_file(str(path), default_timeout=30).run()
    assert any("Model not found" in e.value for e in at.error)


def test_board_svg_supports_pgn_arrow_fallback(monkeypatch):
    import chess.pgn
    import chess.svg

    from blunder_radar.app.dashboard import board_svg

    arrow_cls = chess.svg.Arrow
    monkeypatch.delattr(chess.svg, "Arrow")
    monkeypatch.setattr(chess.pgn, "Arrow", arrow_cls, raising=False)
    svg = board_svg(chess.STARTING_FEN, {"e4": 0.5}, played_uci="e2e4")
    assert "<svg" in svg


def test_dashboard_position_play_move(tiny_bundle_path, monkeypatch):
    monkeypatch.setenv("BLUNDER_RADAR_MODEL", tiny_bundle_path)
    path = Path(__file__).resolve().parents[1] / "src/blunder_radar/app/dashboard.py"
    at = streamlit_testing.AppTest.from_file(str(path), default_timeout=60).run()
    assert not at.exception
    at.text_input(key="pos_typed_move").input("e4").run()
    at.button(key="pos_play_btn").click().run()
    assert not at.exception
    assert at.session_state["pos_moves"] == ["e2e4"]
    at.button(key="pos_undo_btn").click().run()
    assert not at.exception
    assert at.session_state["pos_moves"] == []
