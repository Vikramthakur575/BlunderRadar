# BlunderRadar

**Predicts how likely a chess player is to blunder on their next move, explains why, and
scores live games in real time.**

Given a position (FEN), both ratings and the mover's clock, BlunderRadar returns a
*calibrated* probability that the side to move makes a blunder (an engine-evaluation drop of
200+ centipawns), a risk band, plain-English reasons, and a danger heatmap of the board.

## Results (held-out games, chronological split)

| | Deployed live model | Same family, may use engine eval |
| :-- | --: | --: |
| Algorithm | LightGBM | LightGBM |
| PR-AUC (random = 0.086) | **0.187** (2.2x lift) | 0.258 (3.0x lift) |
| ROC-AUC | 0.740 | 0.802 |
| Log loss | 0.2636 | 0.2443 |
| Calibration error (ECE) | 0.005 | 0.006 |

- The deployed model uses **no engine evaluation**, so it can run live without Stockfish.
- Probabilities are well calibrated: a predicted 15% really means about 15%
  (`docs/assets/calibration_live_model.png`).
- This is a **modest-signal problem**. Whether someone blunders is mostly noise; the model
  finds real but limited signal. Treat it as a risk indicator, not an oracle.
- Full tables, per-rating-band comparison and caveats: [`docs/RESULTS.md`](docs/RESULTS.md).

## Architecture

```mermaid
flowchart LR
    L[Lichess PGN dump .zst] --> P[Streaming parser<br/>+ blunder labels]
    P --> Q[(Parquet, resumable)]
    Q --> F[Pre-move feature engineering<br/>64 features]
    F --> T[Training: split by game & time<br/>Optuna, calibration, MLflow]
    T --> M[(Model bundle<br/>model + calibrator + metadata)]
    M --> A[FastAPI /score /score-pgn]
    M --> W[Scoring worker]
    TV[Lichess TV feed] --> K[(Kafka<br/>chess_game_moves)]
    R[PGN replay] --> K
    K --> W
    W --> S[(SQLite scores)]
    W --> K2[(Kafka<br/>blunder_risk_scores)]
    A --> D[Streamlit dashboard]
    S --> D
```

## Quick start

```bash
pip install -e ".[all]"

# 1. Data -> features -> model (data/features are already included in this repo's zip)
blunder-radar data run --max-positions 300000        # needs internet for the Lichess dump
blunder-radar features extract --workers 4
blunder-radar model train                            # ~4 min on one CPU

# 2. Serve
blunder-radar serve api                              # http://localhost:8000/docs
blunder-radar serve dashboard                        # http://localhost:8501

# 3. Live mode without Docker or Kafka (offline demo)
blunder-radar stream replay --pgn data/sample/demo_game.pgn --speed 0.5
```

Everything at once with Kafka, MLflow and the dashboard: `docker compose up --build`
(see [`docs/DEMO.md`](docs/DEMO.md)).

Example API call:

```bash
curl -X POST localhost:8000/score -H 'content-type: application/json' -d '{
  "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
  "mover_rating": 1400, "opponent_rating": 1500, "clock_seconds": 20 }'
```

## Deploy

Dashboard on Streamlit Community Cloud (main file `streamlit_app.py`) and the API on Render
(`render.yaml`). Step by step in [`docs/DEPLOY.md`](docs/DEPLOY.md).

## What is in the box

| Area | Where |
| :-- | :-- |
| Streaming data pipeline, resumable checkpoints, quality report | `src/blunder_radar/data/` |
| 64 pre-move features + leakage tests | `src/blunder_radar/features/`, `docs/FEATURES.md` |
| Splits, metrics, training, calibration, MLflow | `src/blunder_radar/modeling/` |
| TreeSHAP explanations, plain-English reasons, heatmap | `src/blunder_radar/explain/` |
| Scorer + FastAPI service | `src/blunder_radar/serving/` |
| Kafka / replay / Lichess TV / SQLite | `src/blunder_radar/streaming/` |
| Streamlit dashboard | `src/blunder_radar/app/dashboard.py` |
| Docker, compose, CI | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |

## Engineering quality

- **81 tests** (pytest), lint clean (`ruff`), CI on every push.
- **Latency:** scoring a position (features + model + explanation) takes about 19 ms on
  average, p95 25 ms on one CPU core; the HTTP route p95 is about 27 ms
  (`python scripts/benchmark_latency.py --http`).
- Seeded randomness, YAML configs, MLflow (SQLite backend) tracking and model registry.

## Two bugs found and fixed during review

1. **Clock leakage.** Lichess's `[%clk]` is the clock *after* a move. Using it as a
   "pre-move" feature leaked the time spent on the move being predicted. It is now derived
   from the mover's previous move; see `docs/FEATURES.md` and `tests/test_clock_leakage.py`.
2. **Train/serve skew** is guarded by a test that rebuilds one position through both the
   batch pipeline and the live scorer and requires identical features.

## Troubleshooting

| Symptom | Fix |
| :-- | :-- |
| `InconsistentVersionWarning ... scikit-learn 1.8.0 ... 1.9.x` | The shipped model was saved with scikit-learn 1.8. Run `pip install -e ".[all]"` again (pins `scikit-learn<1.9`), or retrain locally with `blunder-radar model train` (about 4 minutes). |
| `use_container_width` deprecation warnings | You have an old checkout; Streamlit 1.50+ is required and the dashboard already uses `width="stretch"`. |
| `ConnectionResetError: [WinError 10054]` in the console | Harmless Windows noise when a browser tab is closed or refreshed. |
| Ctrl+C prints a long traceback | Fixed: the launcher now exits cleanly. |

## Verification status (what was and was not tested)

| Component | Status |
| :-- | :-- |
| Data pipeline, features, training, calibration, MLflow registry | Run end-to-end on the 300,000-position dataset |
| Scorer, API, dashboard, SQLite store, replay, worker | Covered by tests; API and dashboard also booted and queried over real HTTP |
| Kafka transport (`kafka_io.py`) | Written but **not run**: no broker in the build environment |
| Lichess TV client (`lichess.py`) | Message handling tested with sample events; **never connected to lichess.org** from the build environment |
| Dockerfile / docker-compose / render.yaml | YAML validated; **images not built** (no Docker in the build environment) |
| Hosting entrypoint (`streamlit_app.py`) and API | Smoke-tested in a clean environment with only `requirements.txt` installed; **not yet deployed** to Streamlit Cloud or Render |
| GitHub Actions CI | Workflow written; not yet run on GitHub |

## Limitations

- All 4,535 games come from **49 minutes of a single day** (2024-01-01), and only games with
  Lichess engine analysis are included, so the sample is selected. There is no drift test.
  Use a larger multi-day dump (`blunder-radar data run`) before drawing strong conclusions.
- Labels depend on the 200 cp threshold and on Stockfish's evaluations.
- Rating and move number carry much of the signal (see `docs/RESULTS.md`).

Data: [Lichess open database](https://database.lichess.org) (CC0). Please credit Lichess if
you publish results.
