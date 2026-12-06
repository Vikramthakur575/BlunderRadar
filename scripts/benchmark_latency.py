"""Measure scoring latency (model + features + explanation) on real positions.

Usage:  python scripts/benchmark_latency.py [--n 500] [--http]
"""

from __future__ import annotations

import argparse
import statistics
import time

import pandas as pd

from blunder_radar.modeling.dataset import load_features
from blunder_radar.serving.scorer import BlunderScorer


def pctl(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--positions", default="data/processed/positions.parquet")
    ap.add_argument("--http", action="store_true", help="also time the FastAPI /score route")
    args = ap.parse_args()

    scorer = BlunderScorer.from_paths()
    df = load_features(args.positions).sample(args.n, random_state=0)
    rows = df[["fen_before", "mover_rating", "opponent_rating", "clock_remaining_seconds"]]
    scorer.score(rows.iloc[0, 0])  # warm-up

    lat = []
    for fen, mr, orr, clk in rows.itertuples(index=False):
        t = time.perf_counter()
        scorer.score(fen, mr, orr, None if pd.isna(clk) else clk)
        lat.append((time.perf_counter() - t) * 1000)
    print(f"scorer.score  n={len(lat)}  mean={statistics.mean(lat):.1f}ms  "
          f"p50={pctl(lat, .5):.1f}ms  p95={pctl(lat, .95):.1f}ms  p99={pctl(lat, .99):.1f}ms")

    if args.http:
        from fastapi.testclient import TestClient

        from blunder_radar.serving.api import create_app

        with TestClient(create_app()) as client:
            lat = []
            for fen, mr, orr, clk in rows.head(200).itertuples(index=False):
                t = time.perf_counter()
                r = client.post("/score", json={"fen": fen, "mover_rating": int(mr),
                                                "opponent_rating": int(orr),
                                                "clock_seconds": None if pd.isna(clk) else float(clk)})
                lat.append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200
            print(f"POST /score   n={len(lat)}  mean={statistics.mean(lat):.1f}ms  "
                  f"p50={pctl(lat, .5):.1f}ms  p95={pctl(lat, .95):.1f}ms")


if __name__ == "__main__":
    main()
