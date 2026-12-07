from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import app, station_history  # noqa: E402


client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_station_history():
    station_history.clear()
    yield
    station_history.clear()


def test_root_endpoint():
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "running"
    assert body["feature_count"] == 19
    assert body["docs_url"] == "/docs"


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_model_info_endpoint():
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["project"] == "RiverSense"
    assert len(body["feature_columns"]) == 19
    assert set(body["multiclass_classes"]) == {"High", "Low", "Medium"}


def test_predict_normal_sample():
    payload = {
        "station_code": 1,
        "water_level_cm": 24.5,
        "water_level_change_1h_cm": -0.2,
        "water_level_change_3h_cm": -0.4,
        "water_alert": 0,
        "rain_value": 3820,
        "rain_detected": 0,
        "heavy_rain": 0,
        "rain_events_6h": 0,
        "soil_value": 0,
        "soil_wet": 0,
        "soil_moisture_percent": 44.0,
        "temperature_c": 31.5,
        "humidity_percent": 64.0,
        "shake_value": 0.004,
        "mpu_tilt_deviation_deg": 0.25,
        "mpu_tilt_max_1h_deg": 0.40,
        "mpu_vibration_1h": 0.004,
        "shake_alert": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["erosion_risk_label"] == 0
    assert body["erosion_risk_class"] == "Low"
    assert 0.0 <= body["high_risk_probability"] <= 1.0


def test_predict_high_risk_sample():
    payload = {
        "station_code": 2,
        "water_level_cm": 63.5,
        "water_level_change_1h_cm": -4.2,
        "water_level_change_3h_cm": 8.5,
        "water_alert": 1,
        "rain_value": 920,
        "rain_detected": 1,
        "heavy_rain": 1,
        "rain_events_6h": 24,
        "soil_value": 1,
        "soil_wet": 1,
        "soil_moisture_percent": 86.5,
        "temperature_c": 27.0,
        "humidity_percent": 94.0,
        "shake_value": 0.095,
        "mpu_tilt_deviation_deg": 6.4,
        "mpu_tilt_max_1h_deg": 6.4,
        "mpu_vibration_1h": 0.068,
        "shake_alert": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["erosion_risk_label"] == 1
    assert body["erosion_risk_class"] == "High"
    assert body["high_risk_probability"] > 0.5


def test_predict_rejects_out_of_range_water_level():
    resp = client.post("/predict", json={"water_level_cm": 120.0})
    assert resp.status_code == 422


def test_predict_mqtt_buffers_station_history():
    payload = {
        "station_id": "NodeTest",
        "station_code": 1,
        "water_level": 35.0,
        "rain_value": 3600,
        "soil_value": 0,
        "temperature": 29.0,
        "humidity": 72.0,
        "shake_value": 0.01,
    }
    first = client.post("/predict-mqtt", json=payload)
    second = client.post("/predict-mqtt", json=payload)
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["buffered_history_count"] == 1
    assert second.json()["buffered_history_count"] == 2


def test_predict_mqtt_handles_missing_temp_and_separates_stations():
    node_a = client.post(
        "/predict-mqtt",
        json={
            "station_id": "NodeA",
            "station_code": 1,
            "water_level": 60.0,
            "rain_value": 1200,
            "soil_value": 1,
            "temperature": None,
            "humidity": float("nan") if False else None,
            "shake_value": 0.09,
        },
    )
    node_b = client.post(
        "/predict-mqtt",
        json={
            "station_id": "NodeB",
            "station_code": 2,
            "water_level": 20.0,
            "rain_value": 3900,
            "soil_value": 0,
            "shake_value": 0.005,
        },
    )
    assert node_a.status_code == 200
    assert node_b.status_code == 200
    assert node_a.json()["buffered_history_count"] == 1
    assert node_b.json()["buffered_history_count"] == 1
    assert node_a.json()["erosion_risk_label"] == 1
    assert node_b.json()["erosion_risk_label"] == 0
