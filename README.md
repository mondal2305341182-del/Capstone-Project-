# RiverSense — Riverbank Erosion Risk Prediction & Early Warning System

**Course:** SE-331 | **Section:** 41_E1 | **Program:** B.Sc. in Software Engineering, Daffodil International University

RiverSense is an IoT and Machine Learning prototype that monitors riverbank environmental conditions using an ESP32-S3 sensor node, streams telemetry over MQTT WebSockets, scores 1-hour erosion risk via a FastAPI inference service, and displays live readings and alerts on a web dashboard.

> **Prototype & Research Integrity Notice:** The bundled `.joblib` models were trained on synthetic proxy-labeled data (`RiverSense_Synthetic_5000_Rows.csv`) for academic prototype demonstration and do not represent verified real-world riverbank erosion prediction accuracy.

## Team Members

| Member | Student ID | GitHub |
| --- | --- | --- |
| Dhroubo Jyoti Mondal | 232-35-182 | [@mondal2305341182-del](https://github.com/mondal2305341182-del) |
| Hasib ur Rahman | 232-35-590 | [@hasibur-rhman](https://github.com/hasibur-rhman) |
| Masoud Ibna Mostofa | 232-35-551 | [@masoud553](https://github.com/masoud553) |

## Repository Structure

```text
├── backend/                          # FastAPI ML inference service & trained models
│   ├── app.py                        # API endpoints (/predict, /predict-mqtt, /model-info, /health)
│   ├── Dockerfile                    # Container build for port 7860
│   ├── requirements.txt              # Production dependencies
│   ├── requirements-dev.txt          # Test dependencies
│   ├── riversense_binary_model.joblib
│   ├── riversense_3class_model.joblib
│   ├── riversense_model_metadata.json
│   └── tests/test_api.py             # FastAPI endpoint tests
├── frontend/
│   └── index.html                    # Live MQTT + ML early-warning dashboard
├── docs/
│   └── mqtt-schema.md                # ESP32-S3 MQTT payload format & derived thresholds
├── index.html                        # Root dashboard entry for static hosting
├── vercel.json                       # Vercel static output configuration (frontend/)
├── docker-compose.yml                # Local backend + frontend container stack
├── .env.example                      # Configuration reference
├── Evaluation/                       # Course evaluation archive
└── Riverbank Erosion Prediction/     # Proposal, presentation slides, and early UI mockup
```

## Hardware Sensors

- **Water Level:** JSN-SR04T waterproof ultrasonic sensor (0–75 cm demo scale)
- **Bank Tilt & Vibration:** MPU6050 accelerometer/gyroscope and SW-420 vibration sensor
- **Soil Moisture:** Digital soil moisture probe
- **Rainfall:** FC-37 / YL-83 rain sensor (ADC 0–4095)
- **Temperature & Humidity:** DHT22

## ML Models & Evaluation Summary

Model family: **Gradient Boosting (`HistGB`)** over 19 engineered and raw sensor features (`riversense_model_metadata.json`).

- **Binary Classifier (High Risk in Next 1h — Test Split):**
  - Accuracy: `0.8590` | Precision: `0.8246` | Recall: `0.8538` | F1: `0.8389` | ROC-AUC: `0.9474`
- **3-Class Classifier (`Low` / `Medium` / `High` — Test Split):**
  - Accuracy: `0.8469` | Macro F1: `0.8559` | Macro OvR ROC-AUC: `0.9545`

## Running Locally

### Option 1: Python + Static Server

```bash
# Terminal 1: Start the FastAPI backend
cd backend
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860

# Terminal 2: Serve the frontend
cd frontend
python3 -m http.server 8080
```

Open `http://localhost:8080` (automatically connects to `http://localhost:7860`, or pass `?api=https://backend-capstone-3qkn.onrender.com` to target the remote Render instance).

### Option 2: Docker Compose

```bash
docker compose up --build
```

- Backend API & Swagger docs: `http://localhost:7860/docs`
- Frontend dashboard: `http://localhost:8080`

## Running Tests

```bash
pip install -r backend/requirements.txt -r backend/requirements-dev.txt
pytest backend/tests -v
```
