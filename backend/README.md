# RiverSense Backend API

FastAPI inference service for the RiverSense IoT and ML riverbank erosion monitoring system.

> **Prototype Notice:** The bundled `.joblib` models were trained on synthetic proxy-labeled data (`RiverSense_Synthetic_5000_Rows.csv`) for academic prototype demonstration and do not represent verified real-world erosion prediction accuracy.

## Endpoints

- `GET /` — Service status and summary metadata
- `GET /health` — Health check
- `GET /model-info` — Loaded model feature columns, class labels, and evaluation metrics
- `GET /docs` — Interactive Swagger UI
- `POST /predict` — Predict erosion risk from the full 19-feature payload
- `POST /predict-mqtt` — Predict directly from raw ESP32-S3 MQTT readings (maintains in-memory rolling 1h/3h/6h station history)

## Local Run

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```
