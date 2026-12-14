import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DROP_COLS = {"Flow ID", "Src IP", "Dst IP", "Timestamp", "Label", "marker"}


def load_scada_pair(raw_dir: str = r"data\raw\scada"):
    base = Path(raw_dir)
    train_path = base / "iec104_CICFLOWMETER_train_final.csv"
    test_path = base / "iec104_CICFLOWMETER_test_final.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Expected {train_path.name} and {test_path.name} in {base}"
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def clean_scada_split(df: pd.DataFrame, feature_cols: list[str] | None = None):
    data = df.copy()
    labels_clean = data["Label"].astype(str).str.strip()
    y_binary = np.where(labels_clean.str.upper() == "NORMAL", 0, 1).astype(np.int64)

    if feature_cols is None:
        candidate_cols = [c for c in data.columns if c not in DROP_COLS]
        numeric_df = data[candidate_cols].apply(pd.to_numeric, errors="coerce")
        numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)
        valid_cols = [c for c in numeric_df.columns if not numeric_df[c].isna().all()]
        X = numeric_df[valid_cols].copy()
        feature_cols = valid_cols
    else:
        numeric_df = data.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
        X = numeric_df.replace([np.inf, -np.inf], np.nan).copy()

    return X, y_binary, labels_clean, feature_cols


def impute_scada(X_train: pd.DataFrame, X_test: pd.DataFrame):
    medians = X_train.median(numeric_only=True)
    X_train_clean = X_train.fillna(medians)
    X_test_clean = X_test.fillna(medians)
    return X_train_clean, X_test_clean


def process_scada(raw_dir: str = r"data\raw\scada", out_dir: str = r"data\processed"):
    train_df, test_df = load_scada_pair(raw_dir)
    X_tr, y_tr, _, feat_cols = clean_scada_split(train_df)
    X_te, y_te, _, _ = clean_scada_split(test_df, feature_cols=feat_cols)
    X_tr, X_te = impute_scada(X_tr, X_te)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    npz_file = out_path / "scada_processed.npz"

    np.savez_compressed(
        npz_file,
        X_train=X_tr.to_numpy(dtype=np.float32),
        X_test=X_te.to_numpy(dtype=np.float32),
        y_train=y_tr.astype(np.int64),
        y_test=y_te.astype(np.int64),
        feature_names=np.array(feat_cols, dtype=object),
    )

    print(f"Saved: {npz_file}")
    print(f"Features: {len(feat_cols)}")
    print(f"X_train: {X_tr.shape}, y_train (0/1): {np.bincount(y_tr).tolist()}")
    print(f"X_test:  {X_te.shape}, y_test  (0/1): {np.bincount(y_te).tolist()}")
    print(f"Remaining NaNs -> train: {X_tr.isna().sum().sum()}, test: {X_te.isna().sum().sum()}")


def process_pmu(
    raw_dir: str = r"data\raw\pmu",
    out_dir: str = r"data\processed",
    test_size: float = 0.2,
    seed: int = 42,
):
    base = Path(raw_dir)
    csv_files = sorted(base.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {base}")

    df = pd.concat([pd.read_csv(p) for p in csv_files], ignore_index=True)
    if "marker" not in df.columns:
        raise KeyError("Expected 'marker' column in PMU dataset.")

    marker_clean = df["marker"].astype(str).str.strip().str.lower()
    y = np.where(marker_clean == "natural", 0, 1).astype(np.int64)

    candidate_cols = [c for c in df.columns if c not in DROP_COLS]
    numeric_df = df[candidate_cols].apply(pd.to_numeric, errors="coerce")
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)
    valid_cols = [c for c in numeric_df.columns if not numeric_df[c].isna().all()]
    X = numeric_df[valid_cols].copy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    medians = X_tr.median(numeric_only=True)
    X_tr = X_tr.fillna(medians)
    X_te = X_te.fillna(medians)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    npz_file = out_path / "pmu_processed.npz"

    np.savez_compressed(
        npz_file,
        X_train=X_tr.to_numpy(dtype=np.float32),
        X_test=X_te.to_numpy(dtype=np.float32),
        y_train=y_tr.astype(np.int64),
        y_test=y_te.astype(np.int64),
        feature_names=np.array(valid_cols, dtype=object),
    )

    print(f"Saved: {npz_file}")
    print(f"Features: {len(valid_cols)}")
    print(f"X_train: {X_tr.shape}, y_train (0=Natural/1=Attack): {np.bincount(y_tr).tolist()}")
    print(f"X_test:  {X_te.shape}, y_test  (0=Natural/1=Attack): {np.bincount(y_te).tolist()}")
    print(f"Remaining NaNs -> train: {X_tr.isna().sum().sum()}, test: {X_te.isna().sum().sum()}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess Smart Grid IDS datasets.")
    parser.add_argument("--source", choices=["scada", "pmu"], default="scada")
    args = parser.parse_args()

    if args.source == "scada":
        process_scada()
    elif args.source == "pmu":
        process_pmu()


if __name__ == "__main__":
    main()
