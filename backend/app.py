"""
RiverSense FastAPI Inference Server for Hugging Face Spaces
Serves predictions from riversense_binary_model.joblib and riversense_3class_model.joblib.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
BINARY_MODEL_PATH = BASE_DIR / "riversense_binary_model.joblib"
MULTICLASS_MODEL_PATH = BASE_DIR / "riversense_3class_model.joblib"
METADATA_PATH = BASE_DIR / "riversense_model_metadata.json"

binary_model = joblib.load(BINARY_MODEL_PATH)
mc_bundle = joblib.load(MULTICLASS_MODEL_PATH)
mc_pipeline = mc_bundle["pipeline"]
mc_encoder = mc_bundle["label_encoder"]
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
FEATURE_COLS: List[str] = metadata["feature_columns"]

# Rolling in-memory station history (up to 6 hours) for raw MQTT payloads
station_history: Dict[str, Deque[Dict]] = defaultdict(lambda: deque(maxlen=120))

app = FastAPI(
    title="RiverSense Erosion Risk API",
    description="Prototype inference API for RiverSense IoT & ML capstone (synthetic proxy model).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FeaturePayload(BaseModel):
    station_code: int = Field(1, ge=1)
    water_level_cm: float = Field(..., ge=0.0, le=75.0)
    water_level_change_1h_cm: float = 0.0
    water_level_change_3h_cm: float = 0.0
    water_alert: Optional[int] = None
    rain_value: int = Field(3800, ge=0, le=4095)
    rain_detected: Optional[int] = None
    heavy_rain: Optional[int] = None
    rain_events_6h: int = Field(0, ge=0)
    soil_value: int = Field(0, ge=0, le=1)
    soil_wet: Optional[int] = None
    soil_moisture_percent: Optional[float] = Field(None, ge=0.0, le=100.0)
    temperature_c: Optional[float] = None
    humidity_percent: Optional[float] = None
    shake_value: float = Field(0.005, ge=0.0)
    mpu_tilt_deviation_deg: Optional[float] = Field(None, ge=0.0)
    mpu_tilt_max_1h_deg: Optional[float] = Field(None, ge=0.0)
    mpu_vibration_1h: Optional[float] = Field(None, ge=0.0)
    shake_alert: Optional[int] = None


class MqttPayload(BaseModel):
    station_id: str = "Node1"
    station_code: int = 1
    water_level: float = Field(..., ge=0.0, le=75.0, description="Calibrated water level in cm (0-75)")
    water_alert: Optional[int] = None
    rain_value: int = Field(3800, ge=0, le=4095)
    heavy_rain: Optional[int] = None
    soil_value: int = Field(0, ge=0, le=1)
    soil_wet: Optional[int] = None
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    shake_value: float = Field(0.005, ge=0.0)
    shake_alert: Optional[int] = None


def _clean_optional_float(value: Optional[float]) -> float:
    if value is None or math.isnan(value):
        return float(np.nan)
    return float(value)


def _score_dataframe(df_in: pd.DataFrame) -> Dict:
    df_ordered = df_in[FEATURE_COLS]
    bin_pred = int(binary_model.predict(df_ordered)[0])
    bin_prob = float(binary_model.predict_proba(df_ordered)[0, 1])

    mc_idx = int(mc_pipeline.predict(df_ordered)[0])
    mc_label = str(mc_encoder.inverse_transform([mc_idx])[0])
    mc_probs_arr = mc_pipeline.predict_proba(df_ordered)[0]
    mc_probs = {str(cls): round(float(p), 4) for cls, p in zip(mc_encoder.classes_, mc_probs_arr)}

    return {
        "erosion_risk_label": bin_pred,
        "high_risk_probability": round(bin_prob, 4),
        "erosion_risk_class": mc_label,
        "class_probabilities": mc_probs,
        "model_name": metadata.get("best_binary_model"),
        "synthetic_proxy_notice": "Prototype prediction from synthetic proxy-trained model.",
    }


@app.get("/")
def root() -> Dict:
    return {
        "service": "RiverSense Erosion Risk API",
        "status": "running",
        "best_binary_model": metadata.get("best_binary_model"),
        "feature_count": len(FEATURE_COLS),
        "docs_url": "/docs",
    }


@app.get("/health")
def health() -> Dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> Dict:
    return {
        "project": metadata.get("project"),
        "dataset": metadata.get("dataset"),
        "best_binary_model": metadata.get("best_binary_model"),
        "feature_columns": FEATURE_COLS,
        "binary_classes": metadata.get("binary_classes"),
        "multiclass_classes": metadata.get("multiclass_classes"),
        "binary_val_metrics": metadata.get("binary_val_metrics"),
        "binary_test_metrics": metadata.get("binary_test_metrics"),
        "multiclass_test_metrics": metadata.get("multiclass_test_metrics"),
        "research_integrity_notice": metadata.get("research_integrity_notice"),
    }


@app.post("/predict")
def predict_features(payload: FeaturePayload) -> Dict:
    rain_detected = payload.rain_detected if payload.rain_detected is not None else int(payload.rain_value <= 2850)
    heavy_rain = payload.heavy_rain if payload.heavy_rain is not None else int(payload.rain_value <= 1500)
    soil_wet = payload.soil_wet if payload.soil_wet is not None else int(payload.soil_value == 1)
    soil_pct = payload.soil_moisture_percent if payload.soil_moisture_percent is not None else (75.0 if soil_wet else 45.0)
    water_alert = payload.water_alert if payload.water_alert is not None else int(payload.water_level_cm >= 55.0)

    tilt_est = payload.mpu_tilt_deviation_deg if payload.mpu_tilt_deviation_deg is not None else min(20.0, payload.shake_value * 65.0)
    tilt_max_1h = payload.mpu_tilt_max_1h_deg if payload.mpu_tilt_max_1h_deg is not None else tilt_est
    vib_1h = payload.mpu_vibration_1h if payload.mpu_vibration_1h is not None else payload.shake_value
    shake_alert = payload.shake_alert if payload.shake_alert is not None else int(payload.shake_value >= 0.08 or tilt_est >= 5.0)

    row = {
        "station_code": payload.station_code,
        "water_level_cm": payload.water_level_cm,
        "water_level_change_1h_cm": payload.water_level_change_1h_cm,
        "water_level_change_3h_cm": payload.water_level_change_3h_cm,
        "water_alert": water_alert,
        "rain_value": payload.rain_value,
        "rain_detected": rain_detected,
        "heavy_rain": heavy_rain,
        "rain_events_6h": payload.rain_events_6h,
        "soil_value": payload.soil_value,
        "soil_wet": soil_wet,
        "soil_moisture_percent": soil_pct,
        "temperature_c": _clean_optional_float(payload.temperature_c),
        "humidity_percent": _clean_optional_float(payload.humidity_percent),
        "shake_value": payload.shake_value,
        "mpu_tilt_deviation_deg": tilt_est,
        "mpu_tilt_max_1h_deg": tilt_max_1h,
        "mpu_vibration_1h": vib_1h,
        "shake_alert": shake_alert,
    }
    return _score_dataframe(pd.DataFrame([row]))


@app.post("/predict-mqtt")
def predict_mqtt(payload: MqttPayload) -> Dict:
    now = datetime.now(timezone.utc)
    hist = station_history[payload.station_id]

    rain_detected = int(payload.rain_value <= 2850)
    heavy_rain = payload.heavy_rain if payload.heavy_rain is not None else int(payload.rain_value <= 1500)
    soil_wet = payload.soil_wet if payload.soil_wet is not None else int(payload.soil_value == 1)
    water_alert = payload.water_alert if payload.water_alert is not None else int(payload.water_level >= 55.0)

    # Approximate continuous/derived features when hardware only provides digital soil & shake magnitude
    soil_pct_est = 75.0 if soil_wet == 1 else 45.0
    tilt_est = min(20.0, payload.shake_value * 65.0)
    shake_alert = payload.shake_alert if payload.shake_alert is not None else int(payload.shake_value >= 0.08 or tilt_est >= 5.0)

    # Compute rolling history features from recent buffered readings
    wl_1h_ago = payload.water_level
    wl_3h_ago = payload.water_level
    for item in reversed(hist):
        age_sec = (now - item["ts"]).total_seconds()
        if age_sec >= 3600.0:
            wl_1h_ago = item["water_level"]
            break
        wl_1h_ago = item["water_level"]

    for item in reversed(hist):
        age_sec = (now - item["ts"]).total_seconds()
        if age_sec >= 10800.0:
            wl_3h_ago = item["water_level"]
            break
        wl_3h_ago = item["water_level"]

    recent_1h = [item for item in hist if (now - item["ts"]).total_seconds() <= 3600.0]
    recent_6h = [item for item in hist if (now - item["ts"]).total_seconds() <= 21600.0]

    rain_events_6h = rain_detected + sum(item["rain_detected"] for item in recent_6h)
    tilt_max_1h = max([tilt_est] + [item["tilt_est"] for item in recent_1h])
    vib_1h = (payload.shake_value + sum(item["shake_value"] for item in recent_1h)) / (1 + len(recent_1h))

    hist.append({
        "ts": now,
        "water_level": payload.water_level,
        "rain_detected": rain_detected,
        "tilt_est": tilt_est,
        "shake_value": payload.shake_value,
    })

    row = {
        "station_code": payload.station_code,
        "water_level_cm": payload.water_level,
        "water_level_change_1h_cm": payload.water_level - wl_1h_ago,
        "water_level_change_3h_cm": payload.water_level - wl_3h_ago,
        "water_alert": water_alert,
        "rain_value": payload.rain_value,
        "rain_detected": rain_detected,
        "heavy_rain": heavy_rain,
        "rain_events_6h": rain_events_6h,
        "soil_value": payload.soil_value,
        "soil_wet": soil_wet,
        "soil_moisture_percent": soil_pct_est,
        "temperature_c": _clean_optional_float(payload.temperature),
        "humidity_percent": _clean_optional_float(payload.humidity),
        "shake_value": payload.shake_value,
        "mpu_tilt_deviation_deg": tilt_est,
        "mpu_tilt_max_1h_deg": tilt_max_1h,
        "mpu_vibration_1h": vib_1h,
        "shake_alert": shake_alert,
    }
    res = _score_dataframe(pd.DataFrame([row]))
    res["buffered_history_count"] = len(hist)
    return res
