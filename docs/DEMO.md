# 90-second demo script

Prerequisite: `pip install -e ".[dev]"` (models and sample data are included).

**1. Analyze a game (0:00 - 0:40)**
```bash
blunder-radar serve dashboard
```
Open http://localhost:8501, tab **Analyze a game**, click *Analyze game*. Drag the slider
to the move where the risk line peaks: the board shows the danger heatmap, the panel lists
the factors raising or lowering the risk, and (when the PGN has evals) whether it really
was a blunder.

**2. Score one position through the API (0:40 - 1:00)**
```bash
blunder-radar serve api &
curl -X POST localhost:8000/score -H 'content-type: application/json' \
  -d '{"fen":"r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4","mover_rating":1400,"opponent_rating":1500,"clock_seconds":20}'
```
Interactive docs: http://localhost:8000/docs

**3. Live mode (1:00 - 1:30)**
```bash
# terminal A: replay a game as if it were live, scoring each move
blunder-radar stream replay --pgn data/sample/demo_game.pgn --speed 1.0
```
In the dashboard open **Live feed**, choose the game and tick *Auto-refresh*.

**Full stack with Kafka**
```bash
docker compose --profile demo up --build     # replay through Kafka
docker compose --profile live up --build     # real Lichess TV feed
```
Dashboard http://localhost:8501, API :8000, MLflow :5000.
