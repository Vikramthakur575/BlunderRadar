"""
Lichess TV feed client.

Streams the currently featured live game from https://lichess.org/api/tv/feed (public,
no token needed) and normalises it into the worker's event schema.

Be a good API citizen: one open stream at a time, a descriptive User-Agent, and back off
for a full minute when Lichess answers HTTP 429.

NOTE: the response format follows Lichess's published API documentation. The sandbox this
project was built in has no access to lichess.org, so the network path has been exercised
with recorded sample events (see tests) but not against the live service.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from typing import Any

import requests

logger = logging.getLogger("blunder_radar.lichess")

TV_FEED_URL = "https://lichess.org/api/tv/feed"
USER_AGENT = "BlunderRadar/1.0 (educational project)"


class TvFeedNormalizer:
    """Stateful converter from raw TV feed messages to worker events."""

    def __init__(self) -> None:
        self.game_id = "tv"
        self.ratings = {"white": 1500, "black": 1500}
        self._ply = 0

    def feed(self, message: dict[str, Any]) -> dict[str, Any] | None:
        kind = message.get("t")
        data = message.get("d", {})
        if kind == "featured":
            self.game_id = str(data.get("id", "tv"))
            self._ply = 0
            for player in data.get("players", []):
                color = player.get("color")
                rating = player.get("rating")
                if color in self.ratings and isinstance(rating, int):
                    self.ratings[color] = rating
            fen = data.get("fen")
            if fen:
                return self._event(fen, None, None, None)
            return None
        if kind == "fen":
            self._ply += 1
            return self._event(data.get("fen"), data.get("lm"), data.get("wc"), data.get("bc"))
        return None

    def _event(self, fen, last_move, wc, bc) -> dict[str, Any] | None:
        if not fen:
            return None
        return {
            "game_id": self.game_id,
            "fen": fen,
            "last_move": last_move,
            "white_rating": self.ratings["white"],
            "black_rating": self.ratings["black"],
            "white_clock": wc,
            "black_clock": bc,
            "increment": 0,
            "ts": time.time(),
        }


def stream_tv_events(
    max_events: int | None = None,
    max_retries: int = 5,
    session: requests.Session | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield normalised events from the live TV feed, with retry and 429 back-off."""
    sess = session or requests.Session()
    sent = 0
    attempt = 0
    while max_events is None or sent < max_events:
        norm = TvFeedNormalizer()
        try:
            with sess.get(
                TV_FEED_URL,
                headers={"Accept": "application/x-ndjson", "User-Agent": USER_AGENT},
                stream=True,
                timeout=(10, 90),
            ) as resp:
                if resp.status_code == 429:
                    logger.warning("Lichess rate limit hit; waiting 60s")
                    time.sleep(60)
                    continue
                resp.raise_for_status()
                attempt = 0
                for line in resp.iter_lines():
                    if not line:
                        continue
                    event = norm.feed(json.loads(line))
                    if event is None:
                        continue
                    yield event
                    sent += 1
                    if max_events is not None and sent >= max_events:
                        return
        except (requests.RequestException, json.JSONDecodeError) as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            delay = min(60, 2**attempt)
            logger.warning("Stream error (%s); retry %d in %ds", exc, attempt, delay)
            time.sleep(delay)
