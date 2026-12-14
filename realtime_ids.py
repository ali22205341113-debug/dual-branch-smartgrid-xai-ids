import argparse
import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import shap


def load_branch(source: str, fs_method: str, model_key: str):
    meta_path = Path("outputs") / "metrics" / f"{source}_{fs_method}_meta.json"
    model_path = Path("outputs") / "models" / f"{source}_{fs_method}_{model_key}.joblib"
    npz_path = Path("data") / "processed" / f"{source}_processed.npz"

    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing processed data: {npz_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    selected_features = meta["selected_features"]
    data = np.load(npz_path, allow_pickle=True)
    all_features = [str(c) for c in data["feature_names"].tolist()]
    X_train = data["X_train"]

    train_medians = np.nanmedian(X_train, axis=0)
    feat_to_idx = {name: idx for idx, name in enumerate(all_features)}

    missing = [f for f in selected_features if f not in feat_to_idx]
    if missing:
        raise KeyError(f"Selected features not found in {npz_path}: {missing}")

    selected_medians = {f: float(train_medians[feat_to_idx[f]]) for f in selected_features}
    model = joblib.load(model_path)

    explainer = None
    try:
        explainer = shap.TreeExplainer(model)
    except Exception:
        explainer = None

    return model, selected_features, selected_medians, explainer


def explain_single_alert(explainer, x_row: np.ndarray, feature_names: list[str], top_n: int = 3):
    if explainer is None:
        return []
    try:
        shap_vals = explainer.shap_values(x_row)
        if isinstance(shap_vals, list):
            vals = np.array(shap_vals[1])[0]
        elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            vals = shap_vals[0, :, 1]
        else:
            vals = np.array(shap_vals)[0]

        pairs = sorted(
            zip(feature_names, vals.tolist()),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        return [{"feature": name, "shap_impact": round(val, 4)} for name, val in pairs[:top_n]]
    except Exception:
        return []


def main():
    parser = argparse.ArgumentParser(description="Real-Time Smart Grid IDS Listener (UDP + Selective SHAP)")
    parser.add_argument("--source", choices=["scada", "pmu"], default="pmu")
    parser.add_argument("--fs-method", default="rfi")
    parser.add_argument("--model", choices=["xgb", "rf", "et"], default="xgb")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--xai-on-alert", action="store_true", help="Compute SHAP top-3 features on attack alerts")
    args = parser.parse_args()

    model, selected_features, selected_medians, explainer = load_branch(
        args.source, args.fs_method, args.model
    )

    alert_dir = Path("outputs") / "alerts"
    alert_dir.mkdir(parents=True, exist_ok=True)
    alert_log = alert_dir / f"{args.source}_{args.fs_method}_{args.model}_alerts.jsonl"

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))

    print("=" * 68)
    print(f"[REAL-TIME IDS] Listening on udp://{args.host}:{args.port}")
    print(f"Branch: {args.source.upper()} | FS: {args.fs_method.upper()} | Model: {args.model.upper()}")
    print(f"Features ({len(selected_features)}): {selected_features}")
    print(f"XAI on alert: {args.xai_on_alert} | Alert log: {alert_log}")
    print("=" * 68)

    total_seen = 0
    total_alerts = 0
    latencies_ms = []

    try:
        while True:
            packet, _ = sock.recvfrom(65535)
            t0 = time.perf_counter()

            try:
                payload = json.loads(packet.decode("utf-8"))
            except Exception as exc:
                print(f"[WARN] Invalid JSON packet skipped: {exc}")
                continue

            feats_dict = payload.get("features", payload)
            row_vals = []
            for fname in selected_features:
                raw_v = feats_dict.get(fname, selected_medians[fname])
                try:
                    val = float(raw_v)
                    if not np.isfinite(val):
                        val = selected_medians[fname]
                except Exception:
                    val = selected_medians[fname]
                row_vals.append(val)

            x_row = np.array([row_vals], dtype=np.float32)
            pred = int(model.predict(x_row)[0])

            prob_attack = None
            if hasattr(model, "predict_proba"):
                prob_attack = float(model.predict_proba(x_row)[0][1])

            top_reasons = []
            if pred == 1 and args.xai_on_alert:
                top_reasons = explain_single_alert(explainer, x_row, selected_features, top_n=3)

            latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(latency_ms)
            total_seen += 1

            seq_id = payload.get("seq", total_seen)
            true_label = payload.get("true_label", None)

            if pred == 1:
                total_alerts += 1
                alert_record = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "source": args.source,
                    "seq": seq_id,
                    "prediction": "ATTACK",
                    "attack_prob": round(prob_attack, 4) if prob_attack is not None else None,
                    "true_label": true_label,
                    "latency_ms": round(latency_ms, 3),
                    "top_xai_reasons": top_reasons,
                }
                with open(alert_log, "a", encoding="utf-8") as af:
                    af.write(json.dumps(alert_record) + "\n")

                reason_str = (
                    " | XAI: " + ", ".join(f"{r['feature']}({r['shap_impact']:+.2f})" for r in top_reasons)
                    if top_reasons
                    else ""
                )
                prob_str = f" prob={prob_attack:.3f}" if prob_attack is not None else ""
                print(
                    f"[ALERT #{total_alerts}] seq={seq_id} ATTACK{prob_str} "
                    f"latency={latency_ms:.2f}ms{reason_str}"
                )
            else:
                if total_seen % 10 == 0 or total_seen <= 5:
                    print(
                        f"[OK] seq={seq_id} NORMAL latency={latency_ms:.2f}ms "
                        f"(seen={total_seen}, alerts={total_alerts})"
                    )

    except KeyboardInterrupt:
        print("\n[STOPPED] Real-time IDS listener shutting down.")
        if latencies_ms:
            arr = np.array(latencies_ms)
            print(
                f"Summary -> seen={total_seen}, alerts={total_alerts}, "
                f"p50={np.percentile(arr, 50):.2f}ms, p95={np.percentile(arr, 95):.2f}ms, "
                f"mean={arr.mean():.2f}ms"
            )
    finally:
        sock.close()


if __name__ == "__main__":
    main()
