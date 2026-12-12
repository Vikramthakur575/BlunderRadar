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
from typing import Any

import chess
import chess.pgn
import chess.svg
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from blunder_radar.app import ui
from blunder_radar.serving.game_fetch import GameFetchError, fetch_user_games
from blunder_radar.serving.scorer import DEFAULT_MODEL_PATH, BlunderScorer, ply_from_board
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

PRESET_POSITIONS: dict[str, str] = {
    "Starting position": chess.STARTING_FEN,
    "Fried Liver Attack": "r1bqkb1r/pppp1ppp/2n2n2/4p1N1/2B1P3/8/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "Sicilian Najdorf": "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    "Queen's Gambit Declined": "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    "Time-trouble Rook Endgame": "6k1/5ppp/4p3/8/3rP3/5P2/1R3P1P/6K1 w - - 0 32",
}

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


def board_svg(
    fen: str,
    hot: dict[str, float],
    played_uci: str | None = None,
    size: int = 420,
    orientation: chess.Color = chess.WHITE,
) -> str:
    board = chess.Board(fen)
    fill = {chess.parse_square(sq): heat_color(w) for sq, w in hot.items()}
    arrows = []
    if played_uci:
        move = chess.Move.from_uci(played_uci)
        arrow_cls = getattr(chess.svg, "Arrow", None) or chess.pgn.Arrow
        arrows.append(arrow_cls(move.from_square, move.to_square, color="#2f5d50d9"))
    return chess.svg.board(
        board,
        fill=fill,
        arrows=arrows,
        size=size,
        coordinates=True,
        orientation=orientation,
        colors=BOARD_COLORS,
    )


def show_board(svg: str, caption: str = "") -> None:
    cap = f'<div class="br-cap">{caption}</div>' if caption else ""
    st.markdown(f'<div style="text-align:center">{svg}</div>{cap}', unsafe_allow_html=True)


def move_label(m: dict) -> str:
    dots = "." if m["mover"] == "white" else "..."
    return f"{m['move_number']}{dots} {m['san']}"


def _format_fetched_game(g: dict[str, Any]) -> str:
    w_elo = f" ({g['white_rating']})" if g.get("white_rating") else ""
    b_elo = f" ({g['black_rating']})" if g.get("black_rating") else ""
    eval_tag = " · evals" if g.get("has_evals") else ""
    return (
        f"{g['date']} · {g['time_class']} · "
        f"{g['white']}{w_elo} vs {g['black']}{b_elo} · {g['result']}{eval_tag}"
    )


def _format_move_trail(initial_fen: str, uci_moves: list[str]) -> str:
    if not uci_moves:
        return "No moves played yet."
    board = chess.Board(initial_fen)
    parts: list[str] = []
    for uci in uci_moves:
        move = chess.Move.from_uci(uci)
        san = board.san(move)
        if board.turn == chess.WHITE:
            parts.append(f"{board.fullmove_number}. {san}")
        elif not parts:
            parts.append(f"{board.fullmove_number}... {san}")
        else:
            parts.append(san)
        board.push(move)
    return " ".join(parts)


def _line_to_pgn(
    initial_fen: str,
    uci_moves: list[str],
    white_elo: int,
    black_elo: int,
    clock_seconds: int,
    increment_seconds: int,
) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "BlunderRadar Interactive Line"
    game.headers["WhiteElo"] = str(white_elo)
    game.headers["BlackElo"] = str(black_elo)
    game.headers["TimeControl"] = f"{clock_seconds}+{increment_seconds}"
    if initial_fen != chess.STARTING_FEN:
        game.setup(chess.Board(initial_fen))
    node: chess.pgn.GameNode = game
    for uci in uci_moves:
        node = node.add_variation(chess.Move.from_uci(uci))
    return str(game)


def _parse_user_move(board: chess.Board, text: str) -> chess.Move:
    raw = text.strip()
    if not raw:
        raise ValueError("Enter a move.")
    try:
        return board.parse_san(raw)
    except ValueError:
        try:
            move = chess.Move.from_uci(raw.lower())
        except ValueError as exc:
            raise ValueError(f"Invalid move '{raw}'. Try SAN like Nf3 or UCI like g1f3.") from exc
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move '{raw}' in this position.") from None
        return move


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
def load_scorer(path: str, _version: int = 2) -> BlunderScorer:
    return BlunderScorer.from_paths(path)


def _get_fresh_scorer(model_path: str) -> BlunderScorer:
    """Load the cached scorer, reloading the module if Streamlit hot-reloaded over an older cache."""
    scorer = load_scorer(model_path)
    if hasattr(scorer, "score_move_pressures") and hasattr(scorer, "pick_tricky_reply"):
        return scorer
    import importlib

    import blunder_radar.serving.scorer as scorer_mod

    importlib.reload(scorer_mod)
    globals()["BlunderScorer"] = scorer_mod.BlunderScorer
    load_scorer.clear()
    return load_scorer(model_path)


# ------------------------------------------------------------------ tabs
def _step(delta: int, n: int) -> None:
    st.session_state["sel_ply"] = min(n, max(1, st.session_state.get("sel_ply", 1) + delta))


def _set_ply(ply: int) -> None:
    st.session_state["sel_ply"] = ply


def tab_review(scorer: BlunderScorer) -> None:
    if "pending_pgn" in st.session_state:
        st.session_state["pgn_input"] = st.session_state.pop("pending_pgn")

    moves = st.session_state.get("moves")
    with st.expander("Game (PGN)", expanded=moves is None):
        st.caption("Paste a PGN or fetch recent public games from Chess.com / Lichess.")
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

        st.markdown("---")
        st.markdown("**Fetch recent games by username**")
        fc1, fc2, fc3, fc4 = st.columns([2, 3, 2, 1])
        platform = fc1.selectbox("Platform", ["Chess.com", "Lichess"], key="fetch_platform")
        username = fc2.text_input("Username", placeholder="e.g. hikaru or DrNykterstein",
                                  key="fetch_username")
        time_class = fc3.selectbox("Speed", ["All", "blitz", "rapid", "bullet", "daily"],
                                   key="fetch_time_class")
        max_games = fc4.number_input("Max", 1, 25, 10, key="fetch_max_games")

        if st.button("Fetch games", key="fetch_games_btn"):
            try:
                games = fetch_user_games(
                    platform,
                    username,
                    max_games=int(max_games),
                    time_class=time_class,
                )
            except GameFetchError as exc:
                st.error(str(exc))
                st.session_state.pop("fetched_games", None)
            else:
                if not games:
                    st.info("No matching standard chess games with PGN found for that user.")
                    st.session_state.pop("fetched_games", None)
                else:
                    st.session_state["fetched_games"] = games

        fetched = st.session_state.get("fetched_games")
        if fetched:
            options = list(range(len(fetched)))
            idx = st.selectbox(
                "Select a game",
                options,
                format_func=lambda i: _format_fetched_game(fetched[i]),
                key="fetched_game_idx",
            )
            chosen = fetched[idx]
            lc1, lc2 = st.columns([2, 5])
            if lc1.button("Load & analyze game", key="load_fetched_btn"):
                try:
                    result = scorer.score_pgn(chosen["pgn"])
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["pending_pgn"] = chosen["pgn"]
                    st.session_state["moves"] = result
                    peak = max(result, key=lambda m: m["probability"])
                    st.session_state["sel_ply"] = peak["ply"]
                    st.rerun()
            if chosen.get("url"):
                lc2.caption(f"Game link: {chosen['url']}")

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
    white_avg = df.loc[df["mover"] == "white", "probability"].mean()
    black_avg = df.loc[df["mover"] == "black", "probability"].mean()
    side_note = (
        f"White {white_avg * 100:.1f}% · Black {black_avg * 100:.1f}%"
        if pd.notna(white_avg) and pd.notna(black_avg)
        else f"typical move: {base * 100:.1f}%"
    )

    st.markdown(
        ui.stat_tiles([
            ("Moves scored", str(n), "every half-move in the game"),
            ("Highest risk", f"{peak['probability'] * 100:.1f}%", move_label(peak)),
            ("Average risk", f"{df['probability'].mean() * 100:.1f}%", side_note),
            ("Engine-confirmed blunders", str(confirmed) if has_evals else "n/a",
             "from [%eval] in the PGN" if has_evals else "PGN has no [%eval] comments"),
        ]),
        unsafe_allow_html=True,
    )

    st.plotly_chart(
        timeline_figure(df, st.session_state["sel_ply"], scorer.bundle.risk_thresholds),
        width="stretch", config={"displayModeBar": False},
    )

    top_critical = sorted(moves, key=lambda m: m["probability"], reverse=True)[:3]
    if top_critical:
        jump_cols = st.columns([1.4] + [1.2] * len(top_critical))
        jump_cols[0].caption("Critical moments:")
        for col, cm in zip(jump_cols[1:], top_critical, strict=True):
            col.button(
                f"{move_label(cm)} ({cm['probability'] * 100:.1f}%)",
                key=f"jump_ply_{cm['ply']}",
                on_click=_set_ply,
                args=(cm["ply"],),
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


def _init_position_state() -> None:
    st.session_state.setdefault("pos_initial_fen", chess.STARTING_FEN)
    st.session_state.setdefault("pos_moves", [])
    st.session_state.setdefault("pos_flipped", False)
    st.session_state.setdefault("pos_last_bot_move", None)
    st.session_state.setdefault("pos_fen_input", chess.STARTING_FEN)


def _current_pos_board() -> chess.Board:
    board = chess.Board(st.session_state["pos_initial_fen"])
    for uci in st.session_state["pos_moves"]:
        board.push(chess.Move.from_uci(uci))
    return board


def _game_over_message(board: chess.Board) -> str:
    outcome = board.outcome()
    if outcome is None:
        return "Game over."
    if outcome.winner == chess.WHITE:
        return "Checkmate! White wins."
    if outcome.winner == chess.BLACK:
        return "Checkmate! Black wins."
    return f"Draw ({outcome.termination.name.replace('_', ' ').lower()})."


def tab_position(scorer: BlunderScorer) -> None:
    _init_position_state()
    if "pending_pos_fen" in st.session_state:
        st.session_state["pos_fen_input"] = st.session_state.pop("pending_pos_fen")
    if st.session_state.pop("pending_clear_typed_move", False):
        st.session_state["pos_typed_move"] = ""

    preset_names = list(PRESET_POSITIONS.keys()) + ["Custom FEN"]
    p1, p2, p3 = st.columns([2.2, 4.8, 1.3])
    preset = p1.selectbox("Starting setup", preset_names, key="pos_preset")
    if preset != "Custom FEN" and st.session_state.get("pos_last_preset") != preset:
        st.session_state["pos_last_preset"] = preset
        chosen_fen = PRESET_POSITIONS[preset]
        st.session_state["pos_initial_fen"] = chosen_fen
        st.session_state["pos_moves"] = []
        st.session_state["pos_last_bot_move"] = None
        st.session_state["pending_pos_fen"] = chosen_fen
        st.rerun()
    elif preset == "Custom FEN":
        st.session_state["pos_last_preset"] = "Custom FEN"

    fen_text = p2.text_input("Position (FEN)", key="pos_fen_input")
    p3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if p3.button("Load FEN", key="load_fen_btn"):
        try:
            chess.Board(fen_text)
        except ValueError as exc:
            st.error(f"Invalid FEN: {exc}")
        else:
            st.session_state["pos_initial_fen"] = fen_text
            st.session_state["pos_moves"] = []
            st.session_state["pos_last_bot_move"] = None
            st.session_state["pos_last_preset"] = "Custom FEN"
            st.rerun()

    c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1.3, 1.2, 1.8])
    white_rating = c1.number_input("White rating", 100, 3500, 1500, key="pos_w_elo")
    black_rating = c2.number_input("Black rating", 100, 3500, 1500, key="pos_b_elo")
    clock = c3.number_input("Clock (seconds)", 0, 86400, 120, key="pos_clock")
    inc = c4.number_input("Increment (s)", 0, 600, 0, key="pos_inc")
    play_mode = c5.selectbox(
        "Play mode",
        ["Free play (both sides)", "vs Tricky Bot"],
        key="pos_play_mode",
    )

    board = _current_pos_board()
    side_to_move = "White" if board.turn == chess.WHITE else "Black"
    mover_rating = white_rating if board.turn == chess.WHITE else black_rating
    opp_rating = black_rating if board.turn == chess.WHITE else white_rating

    if not board.is_game_over():
        legal_moves = sorted(board.legal_moves, key=lambda mv: board.san(mv))
        move_labels = [f"{board.san(mv)} ({mv.uci()})" for mv in legal_moves]
        pm1, pm2, pm3 = st.columns([2.4, 2.2, 1.4])
        selected_idx = pm1.selectbox(
            f"Choose move for {side_to_move}",
            range(len(legal_moves)),
            format_func=lambda i: move_labels[i],
            key="pos_move_select",
        )
        typed_move = pm2.text_input(
            "Or type move (SAN/UCI)",
            placeholder="e.g. Nf3 or e2e4",
            key="pos_typed_move",
        )
        pm3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if pm3.button("Play move", type="primary", key="pos_play_btn"):
            try:
                move = (
                    _parse_user_move(board, typed_move)
                    if typed_move.strip()
                    else legal_moves[selected_idx]
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["pos_moves"].append(move.uci())
                st.session_state["pos_last_bot_move"] = None
                if typed_move.strip():
                    st.session_state["pending_clear_typed_move"] = True
                board.push(move)

                if play_mode == "vs Tricky Bot" and not board.is_game_over():
                    bot_mover = white_rating if board.turn == chess.WHITE else black_rating
                    bot_opp = black_rating if board.turn == chess.WHITE else white_rating
                    reply = scorer.pick_tricky_reply(
                        board.fen(), bot_mover, bot_opp, clock, inc,
                    )
                    st.session_state["pos_moves"].append(reply["uci"])
                    st.session_state["pos_last_bot_move"] = reply["san"]
                    board.push(chess.Move.from_uci(reply["uci"]))

                st.session_state["pending_pos_fen"] = board.fen()
                st.rerun()

    u1, u2, u3, u4 = st.columns([1, 1, 1.2, 2.2])
    if u1.button("Undo", disabled=not st.session_state["pos_moves"], key="pos_undo_btn"):
        steps = 2 if (play_mode == "vs Tricky Bot" and len(st.session_state["pos_moves"]) >= 2) else 1
        st.session_state["pos_moves"] = st.session_state["pos_moves"][:-steps]
        st.session_state["pos_last_bot_move"] = None
        st.session_state["pending_pos_fen"] = _current_pos_board().fen()
        st.rerun()
    if u2.button("Reset", disabled=not st.session_state["pos_moves"], key="pos_reset_btn"):
        st.session_state["pos_moves"] = []
        st.session_state["pos_last_bot_move"] = None
        st.session_state["pending_pos_fen"] = st.session_state["pos_initial_fen"]
        st.rerun()
    if u3.button("Flip board", key="pos_flip_btn"):
        st.session_state["pos_flipped"] = not st.session_state["pos_flipped"]
        st.rerun()
    if u4.button("Send line to Game review", disabled=not st.session_state["pos_moves"],
                 key="pos_to_review_btn"):
        pgn_line = _line_to_pgn(
            st.session_state["pos_initial_fen"],
            st.session_state["pos_moves"],
            int(white_rating),
            int(black_rating),
            int(clock),
            int(inc),
        )
        try:
            reviewed = scorer.score_pgn(pgn_line, default_clock=float(clock))
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["pending_pgn"] = pgn_line
            st.session_state["moves"] = reviewed
            peak = max(reviewed, key=lambda m: m["probability"])
            st.session_state["sel_ply"] = peak["ply"]
            st.success("Line loaded into the Game review tab!")

    if st.session_state.get("pos_last_bot_move"):
        st.info(f"Tricky Bot replied with **{st.session_state['pos_last_bot_move']}**.")

    last_uci = st.session_state["pos_moves"][-1] if st.session_state["pos_moves"] else None
    orient = chess.BLACK if st.session_state["pos_flipped"] else chess.WHITE

    scored: dict[str, Any] | None = None
    score_err: str | None = None
    if not board.is_game_over():
        try:
            scored = scorer.score(
                board.fen(),
                mover_rating,
                opp_rating,
                clock,
                inc,
                ply=ply_from_board(board),
            )
        except ValueError as exc:
            score_err = str(exc)

    left, right = st.columns([5, 6], gap="large")
    with left:
        hot = scored["hot_squares"] if scored else {}
        show_board(
            board_svg(board.fen(), hot, played_uci=last_uci, orientation=orient),
            "Warmer squares are under more pressure.",
        )
        trail = _format_move_trail(st.session_state["pos_initial_fen"], st.session_state["pos_moves"])
        st.caption(f"Moves played: {trail}")
        st.code(board.fen(), language=None)
    with right:
        if board.is_game_over():
            st.markdown(
                f'<div class="br-card"><div class="br-move">{_game_over_message(board)}</div>'
                '<div class="br-note">Use Undo or Reset to keep exploring variations.</div></div>',
                unsafe_allow_html=True,
            )
        elif score_err:
            st.error(score_err)
        elif scored:
            st.markdown(
                ui.risk_card(
                    scored["probability"],
                    scored["risk_band"],
                    scored["base_rate"],
                    scored["factors"],
                    heading=f"{scored['side_to_move'].title()} to move",
                    subheading=f"Ply {ply_from_board(board)}",
                ),
                unsafe_allow_html=True,
            )

    if not board.is_game_over() and scored:
        with st.expander("Candidate move radar (opponent blunder pressure after your move)"):
            if st.toggle("Scan legal moves in this position", key="pos_show_radar"):
                pressures = scorer.score_move_pressures(
                    board.fen(), mover_rating, opp_rating, clock, inc, limit=12,
                )
                pdf = pd.DataFrame([
                    {
                        "Move": p["san"],
                        "Check": "Yes" if p["is_check"] else "",
                        "Capture": "Yes" if p["is_capture"] else "",
                        "Opponent blunder risk": f"{p['opponent_blunder_prob'] * 100:.1f}%",
                        "Band": p["risk_band"],
                    }
                    for p in pressures
                ])
                st.dataframe(pdf, hide_index=True, width="stretch")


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
    scorer = _get_fresh_scorer(model_path)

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
