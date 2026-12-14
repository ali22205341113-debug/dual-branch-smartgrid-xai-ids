import argparse
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap

from feature_selection import select_features


def main():
    parser = argparse.ArgumentParser(description="Generate SHAP explainability plots.")
    parser.add_argument("--source", choices=["pmu", "scada"], default="pmu")
    parser.add_argument("--fs-method", choices=["rfi", "pca", "rfe", "mi"], default="rfi")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--model-type", choices=["xgb", "rf", "et"], default="xgb")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path("data/processed") / f"{args.source}_processed.npz"
    model_path = Path("outputs/models") / f"{args.source}_{args.fs_method}_{args.model_type}.joblib"
    meta_path = Path("outputs/metrics") / f"{args.source}_{args.fs_method}_meta.json"

    data = np.load(data_path, allow_pickle=True)
    _, X_test_sel, feat_names = select_features(
        method=args.fs_method,
        X_train=data["X_train"],
        y_train=data["y_train"],
        X_test=data["X_test"],
        feature_names=list(data["feature_names"]),
        k=args.top_k,
        seed=args.seed,
    )

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            if "selected_features" in meta and len(meta["selected_features"]) == X_test_sel.shape[1]:
                feat_names = meta["selected_features"]

    model = joblib.load(model_path)
    sample_n = min(args.max_samples, len(X_test_sel))
    X_sample = X_test_sel[:sample_n]

    explainer = shap.Explainer(model.predict, X_sample)
    shap_values = explainer(X_sample)

    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_img = fig_dir / f"{args.source}_{args.fs_method}_{args.model_type}_shap_bar.png"

    plt.figure(figsize=(8, 5))
    shap.plots.bar(shap_values, max_display=len(feat_names), show=False)
    plt.tight_layout()
    plt.savefig(out_img, dpi=300)
    plt.close()
    print(f"Saved SHAP plot to {out_img}")


if __name__ == "__main__":
    main()
