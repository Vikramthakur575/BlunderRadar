# Makes the next batch of commits from the plan. Run it on different days.
# Usage (PowerShell, inside the BlunderRadar folder):
#   .\commit_next.ps1             -> makes 1 commit
#   .\commit_next.ps1 -Count 2    -> makes the next 2 commits
# Dates are the real time you run it (nothing is backdated). Then push:  git push -u origin main
#   .\commit_next.ps1 -Reset     -> deletes the existing .git folder and starts the plan from scratch
param([int]$Count = 1, [switch]$Reset)
if (-not (Test-Path 'pyproject.toml')) { throw 'Run this from the BlunderRadar folder' }
if ($Reset -and (Test-Path '.git')) { Remove-Item -Recurse -Force '.git'; Write-Host 'Old git history removed.' }
if ((Test-Path '.git') -and -not (Test-Path '.git/commit_progress')) {
  git rev-parse --verify HEAD *> $null
  if ($LASTEXITCODE -eq 0) { throw 'This folder already has git history. Run  .\commit_next.ps1 -Reset  to start the staged plan from scratch (it deletes the old .git folder).' }
}
if (-not (Test-Path '.git')) {
  git init -b main
  git config user.name 'Vikram Thakur'
  git config user.email 'vt21928@gmail.com'
  git config core.autocrlf false
}
$state = '.git/commit_progress'
$done = 0
if (Test-Path $state) { $done = [int](Get-Content $state) }
$plan = @(
  @{ title = 'chore: set up project, dependencies and configuration'; body = 'Adds .gitignore, pyproject.toml (core serving dependencies plus train, stream and dev extras), requirements.txt, ruff config, the YAML configs and the typed config loader.'; files = @('.gitignore', 'pyproject.toml', 'requirements.txt', 'ruff.toml', 'configs/config.yaml', 'configs/data_config.yaml', 'configs/model_config.yaml', 'src/blunder_radar/__init__.py', 'src/blunder_radar/config.py') },
  @{ title = 'feat(data): add streaming Lichess data pipeline with blunder labels'; body = 'Streams .zst, .gz and plain PGN files game by game, parses engine evaluations and clocks, labels blunders from the mover perspective, writes resumable partitioned Parquet and a data quality report. Includes test fixtures and tests.'; files = @('src/blunder_radar/data/eval_utils.py', 'src/blunder_radar/data/stream_parser.py', 'src/blunder_radar/data/pipeline.py', 'src/blunder_radar/data/quality_report.py', 'tests/fixtures/sample_eval_games.pgn', 'tests/fixtures/sample_eval_games.pgn.zst', 'tests/test_eval_utils.py', 'tests/test_data_pipeline.py', 'data/data_quality_report.md', 'data/sample/demo_game.pgn') },
  @{ title = 'feat(features): add 64 pre-move features with leakage tests'; body = 'Board features (material, mobility, king safety, pins, hanging pieces, tension), rating, ply and clock features with the pre-move clock fix, parallel extraction to Parquet, the feature dictionary, and tests proving no post-move information leaks in.'; files = @('src/blunder_radar/features/chess_features.py', 'src/blunder_radar/features/context_features.py', 'src/blunder_radar/features/pipeline.py', 'src/blunder_radar/features/__init__.py', 'tests/test_features.py', 'tests/test_clock_leakage.py', 'docs/FEATURES.md') },
  @{ title = 'feat(modeling): add game-level time splits, tuned and calibrated models'; body = 'Chronological splits by game, metrics (PR-AUC, ROC-AUC, log loss, Brier, calibration error), a model bundle, training with Optuna, isotonic calibration and MLflow tracking, plus shared test fixtures.'; files = @('src/blunder_radar/modeling/__init__.py', 'src/blunder_radar/modeling/dataset.py', 'src/blunder_radar/modeling/metrics.py', 'src/blunder_radar/modeling/bundle.py', 'src/blunder_radar/modeling/train.py', 'tests/conftest.py', 'tests/test_splits_metrics.py') },
  @{ title = 'feat(explain): add TreeSHAP reasons and the board danger heatmap'; body = 'Exact per-prediction feature contributions turned into plain-English reasons, and a heatmap of attacked, undefended and pinned pieces and king danger squares. Tests check contributions add up to the model output.'; files = @('src/blunder_radar/explain/__init__.py', 'src/blunder_radar/explain/explainer.py', 'src/blunder_radar/explain/heatmap.py', 'tests/test_bundle_explain.py') },
  @{ title = 'feat(serving): add scorer and FastAPI service'; body = 'Scores a position or a whole PGN with exactly the features used in training, and exposes /score, /score-pgn, /health and /model-info. Tests cover invalid input, train/serve parity and the HTTP API.'; files = @('src/blunder_radar/serving/__init__.py', 'src/blunder_radar/serving/scorer.py', 'src/blunder_radar/serving/api.py', 'tests/test_scorer_api.py') },
  @{ title = 'feat(streaming): add live scoring pipeline'; body = 'SQLite score store, a worker that scores each live move, PGN replay for offline demos, a Lichess TV feed client with back-off, Kafka producer and consumer, and tests.'; files = @('src/blunder_radar/streaming/__init__.py', 'src/blunder_radar/streaming/store.py', 'src/blunder_radar/streaming/worker.py', 'src/blunder_radar/streaming/replay.py', 'src/blunder_radar/streaming/lichess.py', 'src/blunder_radar/streaming/kafka_io.py', 'tests/test_streaming.py') },
  @{ title = 'feat(app): add Streamlit dashboard and theme'; body = 'Game review, position check, live feed and model pages, the stylesheet and HTML components, the theme config, and a headless dashboard test.'; files = @('src/blunder_radar/app/__init__.py', 'src/blunder_radar/app/ui.py', 'src/blunder_radar/app/dashboard.py', '.streamlit/config.toml', 'tests/test_dashboard.py') },
  @{ title = 'feat(cli): add blunder-radar commands and latency benchmark'; body = 'Commands for data, features, model training, serving and streaming, plus a script that benchmarks scoring latency.'; files = @('src/blunder_radar/cli.py', 'scripts/benchmark_latency.py') },
  @{ title = 'feat(models): add trained models, charts and results report'; body = 'The deployed LightGBM model, the comparison model with engine evaluation, the model card, calibration and importance charts, experiment results and the generated results report.'; files = @('models/best_model.joblib', 'models/best_model_with_eval.joblib', 'models/model_card.json', 'docs/assets/calibration_live_model.png', 'docs/assets/feature_importance.png', 'docs/assets/shap_summary.png', 'docs/assets/experiment_results.csv', 'docs/RESULTS.md') },
  @{ title = 'build: add Docker, compose, CI and hosting configuration'; body = 'Dockerfile, compose stack (Kafka, MLflow, API, dashboard), GitHub Actions CI, Render blueprint, Streamlit Cloud entry point and a test that guards the hosting setup.'; files = @('Dockerfile', 'docker-compose.yml', '.github/workflows/ci.yml', 'render.yaml', 'packages.txt', 'streamlit_app.py', 'tests/test_dependencies.py') },
  @{ title = 'docs: add methodology, demo and deploy guides and README'; body = 'Explains labels, leakage prevention, splits, models, calibration and metrics; the 90-second demo script; the deployment guide; and the README with results, architecture and limitations.'; files = @('docs/METHODOLOGY.md', 'docs/DEMO.md', 'docs/DEPLOY.md', 'README.md') }
)
if ($done -ge $plan.Count) { Write-Host 'All commits are already made.'; exit }
$missing = @(); foreach ($s in $plan) { foreach ($f in $s.files) { if (-not (Test-Path $f)) { $missing += $f } } }
if ($missing.Count -gt 0) { throw ('Your folder is missing these files: ' + ($missing -join ', ') + '. Download the latest BlunderRadar_complete.zip and use that folder.') }
$end = [Math]::Min($done + $Count, $plan.Count)
for ($i = $done; $i -lt $end; $i++) {
  $step = $plan[$i]
  foreach ($f in $step.files) { git add -- $f }
  git diff --cached --quiet
  if ($LASTEXITCODE -eq 0) { throw ('Nothing new to commit for: ' + $step.title + '. If this folder already has history, run with -Reset.') }
  git commit -q -m $step.title -m $step.body
  if ($LASTEXITCODE -ne 0) { throw ('Commit failed: ' + $step.title) }
  Set-Content -Path $state -Value ($i + 1)
  Write-Host ("[{0}/{1}] {2}" -f ($i + 1), $plan.Count, $step.title)
}
if ($end -ge $plan.Count) { Write-Host 'All commits made. Final push: git push' } else { Write-Host ('Next time: ' + ($plan.Count - $end) + ' commit(s) left. Now run: git push -u origin main') }
