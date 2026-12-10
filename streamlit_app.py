"""Entry point for hosting (Streamlit Community Cloud, Hugging Face, any `streamlit run`).

Makes the `src/` layout importable without installing the package, then runs the dashboard
script fresh on every Streamlit rerun.
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

runpy.run_path(str(ROOT / "src" / "blunder_radar" / "app" / "dashboard.py"), run_name="__main__")
from fastapi import FastAPI

app = FastAPI(
    title="BlunderRadar API",
    description="Chess Blunder Detection API",
    version="1.0.0"
)

@app.get("/")
async def root():
    return {
        "status": "online",
        "message": "BlunderRadar API is running!",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy"
    }