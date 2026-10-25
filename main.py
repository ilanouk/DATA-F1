"""Point d'entrée : `python main.py` démarre l'API et l'interface sur http://127.0.0.1:8000"""
from __future__ import annotations

import os
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from service import NotReady, Predictor

ROOT = Path(__file__).parent
predictor = Predictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.start_refresh()  # chargement des données + entraînement en arrière-plan
    yield


app = FastAPI(title="F1 Predictor", lifespan=lifespan)


class PredictBody(BaseModel):
    season: int
    round: int
    grid_overrides: dict[str, float] | None = None  # {driver_id: position voulue}


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/api/status")
def status():
    return predictor.get_status()


@app.get("/api/races")
def races(season: int | None = None):
    try:
        return predictor.races(season)
    except NotReady as e:
        raise HTTPException(503, str(e))


@app.post("/api/predict")
def predict(body: PredictBody):
    try:
        return predictor.predict(body.season, body.round, body.grid_overrides)
    except NotReady as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.get("/api/metrics")
def metrics():
    try:
        return predictor.get_metrics()
    except NotReady as e:
        raise HTTPException(503, str(e))


@app.post("/api/refresh")
def refresh():
    started = predictor.start_refresh(force=True)
    return {"started": started}


if __name__ == "__main__":
    port = int(os.environ.get("F1_PORT", "8000"))
    if os.environ.get("F1_NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
