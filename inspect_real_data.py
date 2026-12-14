import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Inspect real CSV columns and label values.")
    parser.add_argument("--source", choices=["pmu", "scada"], required=True)
    args = parser.parse_args()

    folder = Path("data/raw") / args.source
    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {folder}. Put real CSVs there first.")

    df = pd.read_csv(csv_files[0], low_memory=False)
    print(f"File: {csv_files[0]} | Shape: {df.shape}")
    print("\nColumns:")
    for i, col in enumerate(df.columns):
        dtype = df[col].dtype
        nulls = df[col].isna().sum()
        nuniq = df[col].nunique(dropna=True)
        print(f"  [{i}] {col} ({dtype}) | nulls={nulls} | unique={nuniq}")

    candidates = [
        c for c in df.columns
        if any(k in c.lower() for k in ["label", "marker", "class", "attack", "target", "anomaly", "type"])
    ]
    print("\nLikely label columns:", candidates)
    for c in candidates:
        print(f"\nValue counts for '{c}':")
        print(df[c].value_counts(dropna=False).head(15))


if __name__ == "__main__":
    main()
