import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import joblib
import numpy as np
import shap
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "outputs" / "models"
METRICS_DIR = BASE_DIR / "outputs" / "metrics"
ALERTS_DIR = BASE_DIR / "outputs" / "alerts"
ALERTS_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_API_KEY = os.getenv("IDS_API_KEY", "dev-smartgrid-key-2026")


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    if not x_api_key or x_api_key != EXPECTED_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")
    return x_api_key


class PredictRequest(BaseModel):
    source: Literal["pmu", "scada"] = "pmu"
    fs_method: str = "rfi"
    model_name: str = "xgb"
    seq: Optional[int] = None
    true_label: Optional[int] = None
    xai_on_alert: bool = True
    features: Dict[str, float] = Field(default_factory=dict)


class IDSEngine:
    def __init__(self, source: str, fs_method: str, model_name: str):
        self.source = source.lower()
        self.fs_method = fs_method.lower()
        self.model_name = model_name.lower()
        self._lock = threading.Lock()
        self._latencies = deque(maxlen=5000)
        self._seen = 0
        self._alerts = 0

        model_path = MODELS_DIR / f"{self.source}_{self.fs_method}_{self.model_name}.joblib"
        meta_path = METRICS_DIR / f"{self.source}_{self.fs_method}_meta.json"
        alert_path = ALERTS_DIR / f"{self.source}_{self.fs_method}_{self.model_name}_alerts.jsonl"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata not found: {meta_path}")

        self.model = joblib.load(model_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.selected_features = [str(c) for c in meta.get("selected_features", [])]
        medians_raw = meta.get("medians", {})
        self.medians = {
            fname: float(medians_raw[fname]) if fname in medians_raw and medians_raw[fname] is not None else 0.0
            for fname in self.selected_features
        }
        self.alert_path = alert_path
        self._explainer = None

    def _get_explainer(self):
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def _build_vector(self, raw_features: Dict[str, Any]) -> np.ndarray:
        row = []
        for fname in self.selected_features:
            val = raw_features.get(fname, self.medians[fname])
            try:
                fval = float(val)
                if not np.isfinite(fval):
                    fval = self.medians[fname]
            except (TypeError, ValueError):
                fval = self.medians[fname]
            row.append(fval)
        return np.array([row], dtype=np.float32)

    def _compute_shap(self, x_row: np.ndarray, top_k: int = 3):
        explainer = self._get_explainer()
        shap_vals = explainer.shap_values(x_row)
        if isinstance(shap_vals, list):
            vals = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])[0]
        else:
            arr = np.asarray(shap_vals)
            if arr.ndim == 3:
                vals = arr[0, :, -1]
            else:
                vals = arr[0]

        pairs = []
        for idx, fname in enumerate(self.selected_features):
            sv = float(vals[idx])
            pairs.append((abs(sv), fname, round(sv, 4)))
        pairs.sort(key=lambda item: item[0], reverse=True)
        return [
            {"feature": fname, "shap_impact": sv}
            for _, fname, sv in pairs[:top_k]
        ]

    def predict(self, payload: PredictRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        x_row = self._build_vector(payload.features)

        if hasattr(self.model, "predict_proba"):
            prob = float(self.model.predict_proba(x_row)[0][1])
        else:
            pred_raw = int(self.model.predict(x_row)[0])
            prob = float(pred_raw)

        pred_int = 1 if prob >= 0.5 else 0
        pred_label = "ATTACK" if pred_int == 1 else "NORMAL"

        xai_reasons = []
        if pred_int == 1 and payload.xai_on_alert and len(self.selected_features) > 0:
            xai_reasons = self._compute_shap(x_row, top_k=3)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        with self._lock:
            self._seen += 1
            self._latencies.append(latency_ms)
            seq_val = payload.seq if payload.seq is not None else self._seen
            if pred_int == 1:
                self._alerts += 1

        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": self.source,
            "seq": seq_val,
            "prediction": pred_label,
            "attack_prob": round(prob, 4),
            "true_label": payload.true_label,
            "latency_ms": latency_ms,
            "top_xai_reasons": xai_reasons,
        }

        if pred_int == 1:
            with self._lock:
                with open(self.alert_path, "a", encoding="utf-8") as out:
                    out.write(json.dumps(event) + "\n")

        return event

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            lats = sorted(self._latencies)
            seen = self._seen
            alerts = self._alerts

        if not lats:
            p50 = p95 = mean = 0.0
        else:
            n = len(lats)
            p50 = round(lats[int(0.50 * (n - 1))], 3)
            p95 = round(lats[int(0.95 * (n - 1))], 3)
            mean = round(sum(lats) / n, 3)

        return {
            "source": self.source,
            "fs_method": self.fs_method,
            "model": self.model_name,
            "selected_features": self.selected_features,
            "seen_frames": seen,
            "total_alerts": alerts,
            "latency_p50_ms": p50,
            "latency_p95_ms": p95,
            "latency_mean_ms": mean,
            "alert_log_path": str(self.alert_path),
        }


app = FastAPI(
    title="Dual-Branch Smart Grid XAI-IDS API",
    version="1.1.0",
    description="Real-time PMU & SCADA intrusion detection with selective SHAP explainability and API key auth.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_ENGINES: Dict[str, IDSEngine] = {}
_ENGINE_LOCK = threading.Lock()


def get_engine(source: str, fs_method: str = "rfi", model_name: str = "xgb") -> IDSEngine:
    key = f"{source.lower()}_{fs_method.lower()}_{model_name.lower()}"
    with _ENGINE_LOCK:
        if key not in _ENGINES:
            _ENGINES[key] = IDSEngine(source, fs_method, model_name)
        return _ENGINES[key]


@app.get("/health")
def health():
    return {"status": "ok", "service": "smartgrid-xai-ids-api"}


@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict(req: PredictRequest):
    try:
        engine = get_engine(req.source, req.fs_method, req.model_name)
        return engine.predict(req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/metrics", dependencies=[Depends(verify_api_key)])
def metrics(
    source: Literal["pmu", "scada"] = "pmu",
    fs_method: str = "rfi",
    model_name: str = "xgb",
):
    try:
        engine = get_engine(source, fs_method, model_name)
        return engine.stats()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/alerts", dependencies=[Depends(verify_api_key)])
def get_alerts(
    source: Literal["pmu", "scada"] = "pmu",
    fs_method: str = "rfi",
    model_name: str = "xgb",
    limit: int = Query(default=20, ge=1, le=500),
):
    alert_file = ALERTS_DIR / f"{source}_{fs_method}_{model_name}_alerts.jsonl"
    if not alert_file.exists():
        return {"source": source, "count": 0, "alerts": []}

    with open(alert_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    recent = [json.loads(line) for line in lines[-limit:]]
    return {"source": source, "count": len(recent), "alerts": recent}


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("IDS_API_HOST", "127.0.0.1")
    port = int(os.getenv("IDS_API_PORT", "8000"))
    uvicorn.run("api_server:app", host=host, port=port, reload=False)
