import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

from feature_selection import select_features

optuna.logging.set_verbosity(optuna.logging.WARNING)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def tune_xgboost(X_train, y_train, n_trials: int = 15, seed: int = 42) -> dict:
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 250),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": -1,
        }
        split = int(0.8 * len(X_train))
        model = XGBClassifier(**params)
        model.fit(X_train[:split], y_train[:split])
        preds = model.predict(X_train[split:])
        return f1_score(y_train[split:], preds, zero_division=0)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = study.best_params
    best.update({"eval_metric": "logloss", "random_state": seed, "n_jobs": -1})
    return best


def main():
    parser = argparse.ArgumentParser(description="Train Dual-Branch Smart Grid IDS.")
    parser.add_argument("--source", choices=["pmu", "scada"], default="pmu")
    parser.add_argument("--fs-method", choices=["rfi", "pca", "rfe", "mi"], default="rfi")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path("data/processed") / f"{args.source}_processed.npz"
    if not data_path.exists():
        raise FileNotFoundError(f"Run preprocessing.py first so {data_path} exists.")

    data = np.load(data_path, allow_pickle=True)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    feat_names = list(data["feature_names"])

    X_tr_sel, X_te_sel, selected_names = select_features(
        method=args.fs_method,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        feature_names=feat_names,
        k=args.top_k,
        seed=args.seed,
    )

    models_dir = Path("outputs/models")
    metrics_dir = Path("outputs/metrics")
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    results = []

    rf = RandomForestClassifier(n_estimators=150, random_state=args.seed, n_jobs=-1)
    rf.fit(X_tr_sel, y_train)
    rf_pred = rf.predict(X_te_sel)
    results.append({"model": "RandomForest (Supervised)", **compute_metrics(y_test, rf_pred)})
    joblib.dump(rf, models_dir / f"{args.source}_{args.fs_method}_rf.joblib")

    et = ExtraTreesClassifier(n_estimators=150, random_state=args.seed, n_jobs=-1)
    et.fit(X_tr_sel, y_train)
    et_pred = et.predict(X_te_sel)
    results.append({"model": "ExtraTrees (Supervised)", **compute_metrics(y_test, et_pred)})
    joblib.dump(et, models_dir / f"{args.source}_{args.fs_method}_et.joblib")

    best_xgb_params = tune_xgboost(X_tr_sel, y_train, n_trials=args.trials, seed=args.seed)
    xgb = XGBClassifier(**best_xgb_params)
    xgb.fit(X_tr_sel, y_train)
    xgb_pred = xgb.predict(X_te_sel)
    results.append({"model": "XGBoost-Optuna (Supervised)", **compute_metrics(y_test, xgb_pred)})
    joblib.dump(xgb, models_dir / f"{args.source}_{args.fs_method}_xgb.joblib")

    X_tr_normal = X_tr_sel[y_train == 0]
    iso = IsolationForest(contamination=0.1, random_state=args.seed, n_jobs=-1)
    iso.fit(X_tr_normal if len(X_tr_normal) > 0 else X_tr_sel)
    iso_pred = np.where(iso.predict(X_te_sel) == -1, 1, 0)
    results.append({"model": "IsolationForest (Unsupervised)", **compute_metrics(y_test, iso_pred)})
    joblib.dump(iso, models_dir / f"{args.source}_{args.fs_method}_iso.joblib")

    df_res = pd.DataFrame(results)
    csv_out = metrics_dir / f"{args.source}_{args.fs_method}_metrics.csv"
    df_res.to_csv(csv_out, index=False)

    meta_out = metrics_dir / f"{args.source}_{args.fs_method}_meta.json"
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": args.source,
                "fs_method": args.fs_method,
                "selected_features": selected_names,
                "best_xgb_params": best_xgb_params,
            },
            f,
            indent=2,
        )

    print(df_res.to_string(index=False))
    print(f"\nSaved metrics to {csv_out}")


if __name__ == "__main__":
    main()
