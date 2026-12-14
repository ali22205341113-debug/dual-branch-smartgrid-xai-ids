import argparse
import json
import socket
import time
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Live UDP Stream Simulator")
    parser.add_argument("--source", choices=["scada", "pmu"], default="pmu")
    parser.add_argument("--fs-method", default="rfi")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--limit", type=int, default=50, help="Number of frames per cycle (0 = all rows)")
    parser.add_argument("--interval", type=float, default=0.1, help="Seconds between frames")
    parser.add_argument("--loop", action="store_true", help="Continuously loop over frames until stopped (Ctrl+C)")
    args = parser.parse_args()

    npz_path = Path("data") / "processed" / f"{args.source}_processed.npz"
    meta_path = Path("outputs") / "metrics" / f"{args.source}_{args.fs_method}_meta.json"

    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Processed .npz or meta.json not found.")

    data = np.load(npz_path, allow_pickle=True)
    X_test = data["X_test"]
    y_test = data["y_test"]
    all_features = [str(c) for c in data["feature_names"].tolist()]
    feat_to_idx = {name: idx for idx, name in enumerate(all_features)}

    with open(meta_path, "r", encoding="utf-8") as f:
        selected_features = json.load(f)["selected_features"]

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    n = len(X_test) if args.limit <= 0 else min(args.limit, len(X_test))

    mode_str = "CONTINUOUS LOOP" if args.loop else f"SINGLE PASS ({n} frames)"
    print(f"[SIMULATOR] {mode_str} | {args.source.upper()} -> udp://{args.host}:{args.port} (interval={args.interval}s)")

    seq_num = 0
    cycle = 0
    try:
        while True:
            cycle += 1
            for i in range(n):
                seq_num += 1
                feats = {fname: float(X_test[i, feat_to_idx[fname]]) for fname in selected_features}
                msg = {
                    "seq": seq_num,
                    "cycle": cycle,
                    "source": args.source,
                    "true_label": int(y_test[i]),
                    "features": feats,
                }
                sock.sendto(json.dumps(msg).encode("utf-8"), (args.host, args.port))
                time.sleep(args.interval)

            if not args.loop:
                break
            print(f"[SIMULATOR] Completed cycle #{cycle} ({n} frames) -> looping...")
    except KeyboardInterrupt:
        print(f"\n[SIMULATOR] Stopped by user after {seq_num} frames ({cycle} cycle(s)).")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
