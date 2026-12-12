"""Fetch recent public games from Chess.com and Lichess by username."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from typing import Any

USER_AGENT = "BlunderRadar/1.0 (https://github.com/Vikramthakur575/BlunderRadar)"


class GameFetchError(RuntimeError):
    """Raised when public games cannot be fetched from Chess.com or Lichess."""


def _get_text(url: str, accept: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": accept},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise GameFetchError("Player not found.") from exc
        if exc.code == 429:
            raise GameFetchError("Rate limit reached. Please wait a moment and try again.") from exc
        raise GameFetchError(f"Server returned HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        raise GameFetchError(f"Network error: {exc.reason}") from exc
    except TimeoutError as exc:
        raise GameFetchError("Request timed out.") from exc


def _format_utc_date(ts_seconds: int | float | None) -> str:
    if not ts_seconds:
        return "unknown"
    return datetime.fromtimestamp(float(ts_seconds), tz=UTC).strftime("%Y-%m-%d")


def _clean_username(username: str) -> str:
    cleaned = username.strip()
    if not cleaned:
        raise GameFetchError("Please enter a username.")
    return cleaned


def _chesscom_result(white_res: str, black_res: str) -> str:
    if white_res == "win":
        return "1-0"
    if black_res == "win":
        return "0-1"
    draw_codes = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}
    if white_res in draw_codes or black_res in draw_codes:
        return "1/2-1/2"
    return "*"


def fetch_chesscom_games(
    username: str,
    max_games: int = 10,
    time_class: str | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Fetch recent standard chess games for a Chess.com user (newest first)."""
    user = _clean_username(username).lower()
    encoded = urllib.parse.quote(user, safe="")
    archives_url = f"https://api.chess.com/pub/player/{encoded}/games/archives"
    try:
        archives_data = json.loads(_get_text(archives_url, "application/json", timeout=timeout))
    except GameFetchError as exc:
        if "not found" in str(exc).lower():
            raise GameFetchError(f"Chess.com user '{username.strip()}' not found.") from exc
        raise
    except json.JSONDecodeError as exc:
        raise GameFetchError("Invalid response from Chess.com archives endpoint.") from exc

    archives = archives_data.get("archives", [])
    if not archives:
        return []

    tc_filter = time_class.lower().strip() if time_class and time_class.lower() != "all" else None
    collected: list[dict[str, Any]] = []

    for archive_url in reversed(archives):
        try:
            month_data = json.loads(_get_text(archive_url, "application/json", timeout=timeout))
        except json.JSONDecodeError:
            continue
        for g in reversed(month_data.get("games", [])):
            if g.get("rules", "chess") != "chess":
                continue
            pgn = g.get("pgn")
            if not pgn:
                continue
            tc = str(g.get("time_class") or "").lower()
            if tc_filter and tc != tc_filter:
                continue
            white = g.get("white", {})
            black = g.get("black", {})
            collected.append(
                {
                    "platform": "chess.com",
                    "url": str(g.get("url", "")),
                    "date": _format_utc_date(g.get("end_time")),
                    "time_class": tc or "unknown",
                    "time_control": str(g.get("time_control") or ""),
                    "white": str(white.get("username") or "White"),
                    "white_rating": white.get("rating"),
                    "black": str(black.get("username") or "Black"),
                    "black_rating": black.get("rating"),
                    "result": _chesscom_result(
                        str(white.get("result", "")),
                        str(black.get("result", "")),
                    ),
                    "pgn": pgn,
                    "has_evals": "[%eval" in pgn,
                }
            )
            if len(collected) >= max_games:
                return collected

    return collected


def fetch_lichess_games(
    username: str,
    max_games: int = 10,
    time_class: str | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Fetch recent standard chess games for a Lichess user (newest first)."""
    user = _clean_username(username)
    encoded = urllib.parse.quote(user, safe="")
    params: dict[str, str] = {
        "max": str(max(1, min(int(max_games), 50))),
        "pgnInJson": "true",
        "clocks": "true",
        "evals": "true",
        "perfType": time_class.lower().strip()
        if time_class and time_class.lower() not in ("all", "daily")
        else "",
    }
    if time_class and time_class.lower() == "daily":
        params["perfType"] = "correspondence"
    query = urllib.parse.urlencode({k: v for k, v in params.items() if v})
    url = f"https://lichess.org/api/games/user/{encoded}?{query}"

    try:
        raw = _get_text(url, "application/x-ndjson", timeout=timeout)
    except GameFetchError as exc:
        if "not found" in str(exc).lower():
            raise GameFetchError(f"Lichess user '{user}' not found.") from exc
        raise

    games: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            g = json.loads(line)
        except json.JSONDecodeError:
            continue
        if g.get("variant", "standard") != "standard":
            continue
        pgn = g.get("pgn")
        if not pgn:
            continue
        players = g.get("players", {})
        white = players.get("white", {})
        black = players.get("black", {})
        clock = g.get("clock") or {}
        tc_str = (
            f"{clock['initial']}+{clock.get('increment', 0)}"
            if "initial" in clock
            else ""
        )
        winner = g.get("winner")
        status = g.get("status")
        if winner == "white":
            result = "1-0"
        elif winner == "black":
            result = "0-1"
        elif status in {"draw", "stalemate"}:
            result = "1/2-1/2"
        else:
            result = "*"
        ts_ms = g.get("lastMoveAt") or g.get("createdAt")
        games.append(
            {
                "platform": "lichess",
                "url": f"https://lichess.org/{g['id']}" if g.get("id") else "",
                "date": _format_utc_date(ts_ms / 1000.0 if ts_ms else None),
                "time_class": str(g.get("speed") or "unknown"),
                "time_control": tc_str,
                "white": str((white.get("user") or {}).get("name") or "White"),
                "white_rating": white.get("rating"),
                "black": str((black.get("user") or {}).get("name") or "Black"),
                "black_rating": black.get("rating"),
                "result": result,
                "pgn": pgn,
                "has_evals": "[%eval" in pgn,
            }
        )
    return games


def fetch_user_games(
    platform: str,
    username: str,
    max_games: int = 10,
    time_class: str | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Dispatch recent game fetching to Chess.com or Lichess."""
    norm = platform.strip().lower()
    if norm in {"chess.com", "chesscom"}:
        return fetch_chesscom_games(username, max_games=max_games, time_class=time_class, timeout=timeout)
    if norm == "lichess":
        return fetch_lichess_games(username, max_games=max_games, time_class=time_class, timeout=timeout)
    raise GameFetchError(f"Unsupported platform '{platform}'. Choose 'chess.com' or 'lichess'.")
