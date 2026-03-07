from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
import numpy as np
import traceback
import logging
import io

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")

from predict import predict_track, predict_intensity

app = FastAPI(title="Cyclone Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrackRequest(BaseModel):
    lat: float
    lon: float
    number: int = 1
    subbasin: str = "BB"
    dist2land: float = 200.0
    storm_speed: float = 10.0
    landfall: float = 0.0
    storm_dir: float = 330.0
    angle: float = 0.0
    distance_km: float = 0.0
    time_difference: float = 0.0
    month: int = 11
    season: int = 0
    steps: int = 12
    cyclone_name: str = "CYCLONE"
    model_type: str = "CNN-LSTM"


@app.post("/predict/track")
def track_prediction(req: TrackRequest):
    try:
        result = predict_track(req.dict())
        return result
    except Exception as e:
        tb = traceback.format_exc()
        log.error(f"TRACK ERROR:\n{tb}")
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}\n\n{tb}")


@app.get("/predict/track/plot")
def track_plot(
    lat: float, lon: float, number: int = 1, subbasin: str = "BB",
    dist2land: float = 200.0, storm_speed: float = 10.0,
    landfall: float = 0.0, storm_dir: float = 330.0,
    angle: float = 0.0, distance_km: float = 0.0,
    time_difference: float = 0.0, month: int = 11,
    season: int = 0, steps: int = 12,
    cyclone_name: str = "CYCLONE", model_type: str = "CNN-LSTM"
):
    try:
        params = dict(
            lat=lat, lon=lon, number=number, subbasin=subbasin,
            dist2land=dist2land, storm_speed=storm_speed,
            landfall=landfall, storm_dir=storm_dir,
            angle=angle, distance_km=distance_km,
            time_difference=time_difference, month=month,
            season=season, steps=steps,
            cyclone_name=cyclone_name, model_type=model_type
        )
        img_bytes = predict_track(params, return_image=True)
        return StreamingResponse(io.BytesIO(img_bytes), media_type="image/png")
    except Exception as e:
        tb = traceback.format_exc()
        log.error(f"TRACK PLOT ERROR:\n{tb}")
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}\n\n{tb}")


class IntensityRequest(BaseModel):
    lat: float = 14.5
    lon: float = 80.0
    dist2land: float = 200.0
    storm_speed: float = 10.0
    storm_dir: float = 330.0
    season: int = 2023
    month: int = 11
    subbasin: str = "BB"
    nature: str = "TS"
    known_pressure: Optional[float] = None


@app.post("/predict/intensity")
def intensity_prediction(req: IntensityRequest):
    try:
        result = predict_intensity(req.dict())
        return result
    except Exception as e:
        tb = traceback.format_exc()
        log.error(f"INTENSITY ERROR:\n{tb}")
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}\n\n{tb}")


@app.get("/health")
def health():
    return {"status": "ok"}


# ── Debug endpoint: hit this to see exact error ──────────────────────────────
@app.get("/debug/track")
def debug_track():
    """Quick diagnostic — loads models and runs 1 test step."""
    import os, json
    from predict import (
        _load_cnn_lstm, _load_and_prepare_csv,
        TRACK_FEATURES, PROCESSED_DATA_CSV, PROCESSED_IBTRACS_CSV,
        BASE_DIR, DATA_DIR, MODELS_DIR
    )

    info = {
        "BASE_DIR":   BASE_DIR,
        "DATA_DIR":   DATA_DIR,
        "MODELS_DIR": MODELS_DIR,
        "processed_data_csv_exists":    os.path.exists(PROCESSED_DATA_CSV),
        "processed_ibtracs_csv_exists": os.path.exists(PROCESSED_IBTRACS_CSV),
    }

    try:
        df = _load_and_prepare_csv()
        info["csv_shape"]    = list(df.shape)
        info["csv_columns"]  = list(df.columns[:20])
        info["features_ok"]  = [f for f in TRACK_FEATURES if f in df.columns]
        info["features_missing"] = [f for f in TRACK_FEATURES if f not in df.columns]
        info["sample_row"]   = df[TRACK_FEATURES].iloc[0].tolist()
    except Exception as e:
        info["csv_error"] = traceback.format_exc()
        return info

    try:
        _load_cnn_lstm()
        info["models_loaded"] = True
    except Exception as e:
        info["model_error"] = traceback.format_exc()
        return info

    try:
        result = predict_track({
            "lat": 10.0, "lon": 80.0, "subbasin": "BB",
            "dist2land": 200.0, "storm_speed": 10.0,
            "storm_dir": 330.0, "month": 11, "steps": 1
        })
        info["prediction_ok"] = True
        info["result"] = result
    except Exception as e:
        info["prediction_error"] = traceback.format_exc()

    return info