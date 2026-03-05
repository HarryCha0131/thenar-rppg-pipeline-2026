from __future__ import annotations

import argparse
from pathlib import Path

import csv
import numpy as np

from src.metrics.errors import mae, mape, rmse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="rPPG 評估指標計算")
    parser.add_argument(
        "--pred", type=str, required=True, help="預測結果 CSV（含 hr_bpm）"
    )
    parser.add_argument(
        "--gt", type=str, required=True, help="真值 CSV（含 t_sec 與 hr_bpm）"
    )
    parser.add_argument("--output", type=str, default=None, help="輸出結果 CSV")
    return parser.parse_args()


def load_pred(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times = []
    hr = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "hr_bpm" not in row:
                continue
            if "window_start" in row and "window_end" in row:
                t = 0.5 * (float(row["window_start"]) + float(row["window_end"]))
            elif "t_sec" in row:
                t = float(row["t_sec"])
            else:
                continue
            hr_val = float(row["hr_bpm"]) if row["hr_bpm"] != "" else float("nan")
            if np.isfinite(hr_val):
                times.append(t)
                hr.append(hr_val)
    return np.array(times, dtype=np.float64), np.array(hr, dtype=np.float64)


def load_gt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times = []
    hr = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "hr_bpm" not in row:
                continue
            t_key = "t_sec" if "t_sec" in row else "time"
            if t_key not in row:
                continue
            t = float(row[t_key])
            hr_val = float(row["hr_bpm"]) if row["hr_bpm"] != "" else float("nan")
            if np.isfinite(hr_val):
                times.append(t)
                hr.append(hr_val)
    return np.array(times, dtype=np.float64), np.array(hr, dtype=np.float64)


def main() -> None:
    args = parse_args()
    pred_path = Path(args.pred)
    gt_path = Path(args.gt)

    t_pred, hr_pred = load_pred(pred_path)
    t_gt, hr_gt = load_gt(gt_path)

    if len(t_pred) == 0 or len(t_gt) == 0:
        raise ValueError("無法讀取預測或真值資料")

    sort_idx = np.argsort(t_gt)
    t_gt = t_gt[sort_idx]
    hr_gt = hr_gt[sort_idx]

    hr_gt_interp = np.interp(t_pred, t_gt, hr_gt)

    metrics = {
        "mae": mae(hr_gt_interp, hr_pred),
        "rmse": rmse(hr_gt_interp, hr_pred),
        "mape": mape(hr_gt_interp, hr_pred),
        "n": int(len(hr_pred)),
    }

    if args.output:
        out_path = Path(args.output)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
            writer.writeheader()
            writer.writerow(metrics)
        print(f"完成：{out_path}")
    else:
        print(metrics)


if __name__ == "__main__":
    main()
