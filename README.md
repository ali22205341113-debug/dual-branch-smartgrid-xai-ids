# Dual-Branch Smart Grid XAI-IDS

Real-time PMU and SCADA intrusion detection service using machine learning models (including XGBoost), feature selection (RFI/MI/RFE/PCA), selective SHAP explainability on ATTACK alerts, and JSONL audit logging.

## Components
- UDP Streamer & Listener: stream_simulator.py (--loop) and realtime_ids.py (ports 5005/5006)
- REST API Server: api_server.py (FastAPI with X-API-Key auth, /health, /predict, /metrics, /alerts)
- Container & Dependencies: Dockerfile and requirements.txt

## Run API Server
$env:IDS_API_KEY="your-secret-key"
python api_server.py

## Docker Build & Run
docker build -t smartgrid-xai-ids:1.1.0 .
docker run -d --name smartgrid-ids -p 8000:8000 -e IDS_API_KEY="your-secret-key" smartgrid-xai-ids:1.1.0
