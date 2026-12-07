# ESP32-S3 MQTT Telemetry Schema

The hardware node publishes JSON readings to the MQTT broker on topic `riversense/sensors` (`wss://test.mosquitto.org:8081/mqtt` in the web dashboard).

## Raw MQTT Payload (`POST /predict-mqtt`)

| Field | Type | Default / Range | Notes |
| --- | --- | --- | --- |
| `station_id` | string | `"Node1"` | Station identifier used for rolling history buffering |
| `station_code` | int | `1` | Numeric station code |
| `water_level` | float | `0.0` – `75.0` | Calibrated water level in cm |
| `water_alert` | int \| null | derived if omitted | `1` when `water_level >= 55.0` |
| `rain_value` | int | `0` – `4095` (default `3800`) | Raw ADC reading (lower values indicate heavier rain) |
| `heavy_rain` | int \| null | derived if omitted | `1` when `rain_value <= 1500` |
| `soil_value` | int | `0` or `1` (default `0`) | Digital soil sensor state |
| `soil_wet` | int \| null | derived if omitted | `1` when `soil_value == 1` |
| `temperature` | float \| null | optional | Ambient temperature in °C |
| `humidity` | float \| null | optional | Relative humidity in % |
| `shake_value` | float | `>= 0.0` (default `0.005`) | Vibration magnitude (`g`) |
| `shake_alert` | int \| null | derived if omitted | `1` when `shake_value >= 0.08` or estimated tilt `>= 5.0°` |

## Rolling Window Feature Derivation

`backend/app.py` keeps up to `120` recent readings per `station_id` in memory to compute:

- `water_level_change_1h_cm` and `water_level_change_3h_cm`
- `rain_events_6h` (`rain_detected` where `rain_value <= 2850` across the last 6 hours)
- `mpu_tilt_max_1h_deg` and `mpu_vibration_1h` over the last 1 hour
