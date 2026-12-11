"""
BlunderRadar dashboard (Streamlit).

Run:  blunder-radar serve dashboard
Env:  BLUNDER_RADAR_MODEL  path to the model bundle (default models/best_model.joblib)
      BLUNDER_RADAR_DB     SQLite file written by the live worker
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import chess
import chess.pgn
import chess.svg
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from blunder_radar.app import ui
from blunder_radar.serving.scorer import DEFAULT_MODEL_PATH, BlunderScorer
from blunder_radar.streaming.store import ScoreStore

SAMPLE_PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/sample001"]
[WhiteElo "1450"]
[BlackElo "1480"]
[TimeControl "180+2"]
[Result "1-0"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:59] } 2... Nc6 { [%clk 0:02:58] }
3. Bc4 { [%clk 0:02:57] } 3... Nf6 { [%clk 0:02:55] } 4. Ng5 { [%clk 0:02:55] } 4... d5 { [%clk 0:02:52] }
5. exd5 { [%clk 0:02:54] } 5... Nxd5 { [%clk 0:02:50] } 6. Nxf7 { [%clk 0:02:50] } 6... Kxf7 { [%clk 0:02:44] }
7. Qf3+ { [%clk 0:02:47] } 7... Ke6 { [%clk 0:02:38] } 8. Nc3 { [%clk 0:02:44] } 8... Nb4 { [%clk 0:02:30] }
9. O-O { [%clk 0:02:41] } 9... c6 { [%clk 0:02:21] } 10. d4 { [%clk 0:02:38] } 10... Kd7 { [%clk 0:02:09] } 1-0
"""

BOARD_COLORS = {
    "square light": "#f0ead9",
    "square dark": "#b9a98c",
    "margin": "#f6f3ec",
    "coord": "#6b665a",
    "inner border": "#f6f3ec",
    "outer border": "#f6f3ec",
}


# ------------------------------------------------------------------ helpers
def heat_color(weight: float) -> str:
    """Amber (some danger) to deep red (high danger)."""
    w = max(0.0, min(1.0, weight))
    r = 242 + int((200 - 242) * w)
    g = 196 + int((64 - 196) * w)
    b = 109 + int((42 - 109) * w)
    return f"#{r:02x}{g:02x}{b:02x}"


def board_svg(fen: str, hot: dict[str, float], played_uci: str | None = None, size: int = 420) -> str:
    board = chess.Board(fen)
    fill = {chess.parse_square(sq): heat_color(w) for sq, w in hot.items()}
    arrows = []
    if played_uci:
        move = chess.Move.from_uci(played_uci)
        arrow_cls = getattr(chess.svg, "Arrow", None) or chess.pgn.Arrow
        arrows.append(arrow_cls(move.from_square, move.to_square, color="#2f5d50d9"))
    return chess.svg.board(
        board, fill=fill, arrows=arrows, size=size, coordinates=True, colors=BOARD_COLORS
    )


def show_board(svg: str, caption: str = "") -> None:
    cap = f'<div class="br-cap">{caption}</div>' if caption else ""
    st.markdown(f'<div style="text-align:center">{svg}</div>{cap}', unsafe_allow_html=True)


def move_label(m: dict) -> str:
    dots = "." if m["mover"] == "white" else "..."
    return f"{m['move_number']}{dots} {m['san']}"


def timeline_figure(df: pd.DataFrame, selected_ply: int, thresholds: dict[str, float]) -> go.Figure:
    t = thresholds
    ymax = max(float(df["probability"].max()) * 1.25, t["high"] * 1.15)
    fig = go.Figure()
    bands = [
        (0.0, t["low"], "low"),
        (t["low"], t["moderate"], "moderate"),
        (t["moderate"], t["high"], "high"),
        (t["high"], ymax, "very high"),
    ]
    for y0, y1, band in bands:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=ui.BAND_COLORS[band], opacity=0.08, line_width=0)
    labels = [move_label(m) for m in df.to_dict("records")]
    fig.add_trace(
        go.Scatter(x=df["ply"], y=df["probability"], mode="lines",
                   line=dict(color="#9a9486", width=1.3), hoverinfo="skip", showlegend=False)
    )
    fig.add_trace(
        go.Scatter(
            x=df["ply"], y=df["probability"], mode="markers", text=labels, showlegend=False,
            marker=dict(size=9, color=[ui.BAND_COLORS[b] for b in df["risk_band"]],
                        line=dict(color="#fffdf8", width=1.5)),
            hovertemplate="%{text}<br>%{y:.1%}<extra></extra>",
        )
    )
    actual = df[df["actual_blunder"] == True]  # noqa: E712
    if len(actual):
        fig.add_trace(
            go.Scatter(x=actual["ply"], y=actual["probability"], mode="markers",
                       name="Engine-confirmed blunder",
                       marker=dict(symbol="x-thin", size=16, color="#1c211e", line=dict(width=2)),
                       hoverinfo="skip")
        )
    fig.add_vline(x=selected_ply, line_color="#1c211e", line_width=1, line_dash="dot")
    fig.update_layout(
        height=300, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#6b665a"),
        yaxis=dict(range=[0, ymax], tickformat=".0%", gridcolor="#e4ddcc", zeroline=False,
                   title=None),
        xaxis=dict(title="Half-move", showgrid=False, zeroline=False, dtick=2),
        legend=dict(orientation="h", y=1.12, x=0),
        hoverlabel=dict(font_family="Inter, system-ui, sans-serif"),
    )
    return fig


@st.cache_resource(show_spinner="Loading model...")
def load_scorer(path: str) -> BlunderScorer:
    return BlunderScorer.from_paths(path)


# ------------------------------------------------------------------ tabs
def _step(delta: int, n: int) -> None:
    st.session_state["sel_ply"] = min(n, max(1, st.session_state.get("sel_ply", 1) + delta))


def tab_review(scorer: BlunderScorer) -> None:
    moves = st.session_state.get("moves")
    with st.expander("Game (PGN)", expanded=moves is None):
        st.caption("Paste a PGN. Elo headers and [%clk] clock comments sharpen the estimate.")
        pgn = st.text_area("PGN", SAMPLE_PGN, height=190, key="pgn_input",
                           label_visibility="collapsed")
        if st.button("Analyze game", type="primary"):
            try:
                result = scorer.score_pgn(pgn)
            except ValueError as exc:
                st.error(str(exc))
                st.session_state.pop("moves", None)
            else:
                st.session_state["moves"] = result
                peak = max(result, key=lambda m: m["probability"])
                st.session_state["sel_ply"] = peak["ply"]
    moves = st.session_state.get("moves")
    if not moves:
        return

    n = len(moves)
    df = pd.DataFrame(moves)
    if st.session_state.get("sel_ply", 0) > n or st.session_state.get("sel_ply", 0) < 1:
        st.session_state["sel_ply"] = int(df.loc[df["probability"].idxmax(), "ply"])
    base = scorer.bundle.base_rate

    peak = moves[int(df["probability"].idxmax())]
    confirmed = int(df["actual_blunder"].fillna(False).astype(bool).sum())
    has_evals = df["actual_blunder"].notna().any()
    st.markdown(
        ui.stat_tiles([
            ("Moves scored", str(n), "every half-move in the game"),
            ("Highest risk", f"{peak['probability'] * 100:.1f}%", move_label(peak)),
            ("Average risk", f"{df['probability'].mean() * 100:.1f}%",
             f"typical move: {base * 100:.1f}%"),
            ("Engine-confirmed blunders", str(confirmed) if has_evals else "n/a",
             "from [%eval] in the PGN" if has_evals else "PGN has no [%eval] comments"),
        ]),
        unsafe_allow_html=True,
    )

    st.plotly_chart(
        timeline_figure(df, st.session_state["sel_ply"], scorer.bundle.risk_thresholds),
        width="stretch", config={"displayModeBar": False},
    )

    c1, c2, c3 = st.columns([1, 1, 9])
    c1.button("Previous", on_click=_step, args=(-1, n), key="prev_move")
    c2.button("Next", on_click=_step, args=(1, n), key="next_move")
    labels = {m["ply"]: move_label(m) for m in moves}
    ply = c3.select_slider("Move", options=list(range(1, n + 1)), key="sel_ply",
                           format_func=lambda p: labels[p], label_visibility="collapsed")
    m = moves[ply - 1]

    left, right = st.columns([5, 6], gap="large")
    with left:
        show_board(board_svg(m["fen"], m["hot_squares"], m["uci"]),
                   "Position before the move. Warmer squares are under more pressure.")
    with right:
        verdict = None
        if m["actual_blunder"] is not None:
            verdict = ("Engine check: this move was a blunder." if m["actual_blunder"]
                       else "Engine check: this move was not a blunder.")
        st.markdown(
            ui.risk_card(m["probability"], m["risk_band"], base, m["factors"],
                         heading=f"{m['mover'].title()} plays {m['san']}",
                         subheading=f"Move {m['move_number']}", verdict=verdict),
            unsafe_allow_html=True,
        )


def tab_position(scorer: BlunderScorer) -> None:
    fen = st.text_input("Position (FEN), before the move is played", chess.STARTING_FEN)
    c1, c2, c3, c4 = st.columns(4)
    rating = c1.number_input("Player rating", 100, 3500, 1500)
    opp = c2.number_input("Opponent rating", 100, 3500, 1500)
    clock = c3.number_input("Player clock (seconds)", 0, 86400, 120)
    inc = c4.number_input("Increment (seconds)", 0, 600, 0)
    if st.button("Score position", type="primary", key="score_pos"):
        try:
            st.session_state["pos_result"] = (fen, scorer.score(fen, rating, opp, clock, inc))
        except ValueError as exc:
            st.error(str(exc))
            st.session_state.pop("pos_result", None)

    stored = st.session_state.get("pos_result")
    left, right = st.columns([5, 6], gap="large")
    with left:
        if stored:
            show_board(board_svg(stored[0], stored[1]["hot_squares"]),
                       "Warmer squares are under more pressure.")
        else:
            try:
                show_board(board_svg(fen, {}))
            except ValueError:
                st.info("Enter a valid FEN to see the board.")
    with right:
        if stored:
            res = stored[1]
            st.markdown(
                ui.risk_card(res["probability"], res["risk_band"], res["base_rate"],
                             res["factors"], heading=f"{res['side_to_move'].title()} to move"),
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="br-card"><div class="br-move">No score yet</div>'
                        '<div class="br-note">Set the ratings and the clock, then score the '
                        "position. The clock is the time the player has when their turn begins."
                        "</div></div>", unsafe_allow_html=True)


def tab_live(scorer: BlunderScorer) -> None:
    db = st.text_input("Score database", os.getenv("BLUNDER_RADAR_DB", "data/live_game_scores.db"))
    if not Path(db).exists():
        st.markdown('<div class="br-note">No live data yet. Start a replay in a terminal '
                    "(<code>blunder-radar stream replay --pgn data/sample/demo_game.pgn "
                    "--speed 1</code>) and come back.</div>", unsafe_allow_html=True)
        return
    store = ScoreStore(db)
    games = store.games()
    if not games:
        st.markdown('<div class="br-note">The database is empty.</div>', unsafe_allow_html=True)
        return
    c1, c2 = st.columns([3, 2])
    game_id = c1.selectbox("Game", [g["game_id"] for g in games])
    auto = c2.toggle("Refresh every 3 seconds", value=False)
    hist = store.history(game_id)
    if not hist:
        return
    latest = hist[-1]
    left, right = st.columns([5, 6], gap="large")
    with left:
        show_board(board_svg(latest["fen"], latest["hot_squares"], latest["last_move"]),
                   f"After {latest['last_move'] or 'the start'}")
    with right:
        st.markdown(
            ui.risk_card(latest["probability"], latest["risk_band"], scorer.bundle.base_rate,
                         latest["factors"], heading=f"{latest['side'].title()} to move",
                         subheading=f"Position {latest['ply']}"),
            unsafe_allow_html=True,
        )
    df = pd.DataFrame(hist)
    fig = go.Figure(go.Scatter(x=df["ply"], y=df["probability"], mode="lines+markers",
                               line=dict(color="#2f5d50", width=2), marker=dict(size=6)))
    fig.update_layout(height=240, margin=dict(l=8, r=8, t=8, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(tickformat=".0%", gridcolor="#e4ddcc", title=None),
                      xaxis=dict(title="Position", showgrid=False))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if auto:
        time.sleep(3)
        st.rerun()


def tab_model(scorer: BlunderScorer) -> None:
    b = scorer.bundle
    m = b.metrics
    pr, base = m.get("test_cal_pr_auc"), m.get("test_cal_base_rate", b.base_rate)
    tiles = [("Algorithm", b.algorithm.replace("_", " ").title(), f"{len(b.feature_names)} features")]
    if pr:
        tiles.append(("Ranking quality", f"{pr / base:.1f}x", f"PR-AUC {pr:.3f} vs {base:.3f} at random"))
    if m.get("test_cal_roc_auc"):
        tiles.append(("ROC-AUC", f"{m['test_cal_roc_auc']:.2f}", "held-out games"))
    if m.get("test_cal_ece") is not None:
        tiles.append(("Calibration error", f"{m['test_cal_ece']:.3f}",
                      "predicted vs observed rate"))
    st.markdown(ui.stat_tiles(tiles), unsafe_allow_html=True)
    st.markdown(
        '<div class="br-note">Whether a player blunders on a given move is mostly noise, so the '
        "model finds real but limited signal. Read it as a risk indicator. When it says 15%, "
        "about 15 in 100 comparable moves really are blunders (see the calibration chart). "
        "The training sample is one 49-minute window of Lichess games that had engine analysis, "
        "so treat the numbers as a starting point, not a benchmark.</div>",
        unsafe_allow_html=True,
    )
    assets = Path("docs/assets")
    cols = st.columns(2, gap="large")
    for col, name, caption in (
        (cols[0], "calibration_live_model.png", "Calibration on held-out games"),
        (cols[1], "feature_importance.png", "What drives the prediction"),
    ):
        if (assets / name).exists():
            col.image(str(assets / name), caption=caption, width="stretch")


def main() -> None:
    st.set_page_config(page_title="BlunderRadar", layout="wide", initial_sidebar_state="collapsed")
    ui.inject_css()
    st.markdown(ui.masthead(), unsafe_allow_html=True)

    model_path = os.getenv("BLUNDER_RADAR_MODEL", DEFAULT_MODEL_PATH)
    if not Path(model_path).exists():
        st.error(f"Model not found at {model_path}. Run `blunder-radar model train` first.")
        st.stop()
    scorer = load_scorer(model_path)

    t1, t2, t3, t4 = st.tabs(["Game review", "Position check", "Live", "Model"])
    with t1:
        tab_review(scorer)
    with t2:
        tab_position(scorer)
    with t3:
        tab_live(scorer)
    with t4:
        tab_model(scorer)
    st.markdown(ui.footer(), unsafe_allow_html=True)


main()
