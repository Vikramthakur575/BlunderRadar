FROM python:3.11-slim

# libgomp is required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[stream]"

COPY configs ./configs
COPY .streamlit ./.streamlit
COPY models ./models
COPY docs/assets ./docs/assets
COPY data/sample ./data/sample

ENV BLUNDER_RADAR_MODEL=/app/models/best_model.joblib \
    BLUNDER_RADAR_DB=/app/data/live_game_scores.db \
    PYTHONUNBUFFERED=1

EXPOSE 8000 8501
# Hosts such as Render and Hugging Face inject $PORT; default to 8000 locally.
CMD ["sh", "-c", "blunder-radar serve api --host 0.0.0.0 --port ${PORT:-8000}"]
