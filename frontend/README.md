# RiverSense Frontend Dashboard

Static web dashboard that connects to live ESP32-S3 sensor streams over MQTT WebSockets and queries the FastAPI ML inference service for 1-hour riverbank erosion risk predictions.

## Configuration

- **MQTT Broker:** `wss://test.mosquitto.org:8081/mqtt`
- **MQTT Topic:** `riversense/sensors`
- **ML API Base URL:**
  - Defaults to `https://backend-capstone-3qkn.onrender.com` when hosted remotely
  - Automatically uses `http://localhost:7860` when opened on `localhost` or `127.0.0.1`
  - Can be overridden via query parameter: `?api=http://127.0.0.1:7860`

## Local Preview

```bash
cd frontend
python3 -m http.server 8080
```

Then open `http://localhost:8080`. If the hardware node is offline, use **Test Normal Sample** or **Test High-Risk Sample** in the UI to test stateless `/predict` scoring.
