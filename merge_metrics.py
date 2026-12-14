from pathlib import Path
import pandas as pd

metrics_dir = Path("outputs/metrics")
rows = []

for csv_file in sorted(metrics_dir.glob("*_metrics.csv")):
    parts = csv_file.stem.split("_")
    source = parts[0] if len(parts) >= 1 else "unknown"
    fs_method = parts[1] if len(parts) >= 2 else "unknown"
    df = pd.read_csv(csv_file)
    df.insert(0, "fs_method", fs_method)
    df.insert(0, "source", source)
    rows.append(df)

if rows:
    summary = pd.concat(rows, ignore_index=True)
    out_path = metrics_dir / "all_metrics_summary.csv"
    summary.to_csv(out_path, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved combined table to {out_path}")
else:
    print("No *_metrics.csv files found.")
