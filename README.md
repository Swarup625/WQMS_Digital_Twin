# WQMS Secure Digital Twin (AquaTwin)

Water Quality Monitoring System (WQMS) Secure Digital Twin for the **Han River** and **Jin River**, integrating forecasting models (GRU, LSTM, Random Forest), anomaly detection, hybrid security (Isolation Forest + Temporal GRU), MQTT telemetry streaming, and task-aware semantic communication.

## Live Demo (GitHub Pages)

The static dashboard in [`docs/`](docs/) is deployed via GitHub Pages and serves pre-computed snapshots from the FastAPI endpoints:

- **Digital Twin**: `index.html`
- **Semantic Communication**: `semantic.html`
- **MQTT Telemetry**: `mqtt.html`
- **Security Demo**: `security.html`

> **Note:** GitHub Pages hosts static HTML/CSS/JS/JSON only. Live Python script execution (`/api/run/*`) and live MQTT broker streaming (`/api/mqtt/start`) require running the FastAPI server locally.

## Run Locally (Full Interactive Mode)

```bash
pip install fastapi uvicorn jinja2
uvicorn dashboard:app --host 127.0.0.1 --port 8000 --reload
```

Then open `http://127.0.0.1:8000` in your browser.

## Rebuild Static GitHub Pages Snapshots

After updating `digital_twin/` outputs or `dashboard/templates/`, regenerate `docs/` with:

```bash
python build_pages.py
```
