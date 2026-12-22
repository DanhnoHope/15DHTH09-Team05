"""Bước 4 (phương án B): fit residual TUYẾN TÍNH bằng tìm kiếm trên chỉ số closed-loop.

Vì sao có phương án này
-----------------------
Mô hình MLP với nhãn "khớp gia tốc một bước" cho kết quả đóng vòng KÉM hơn baseline.
Nguyên nhân: bộ giải MJX không cho gradient ngược ổn định (solver dùng lax.while_loop),
nên nhãn phải tính bằng sai phân hữu hạn; nhãn này nhiễu và đổi dấu giữa các trạng thái
gần nhau, MLP học cả phần nhiễu và đầu ra lớn làm mất ổn định.

Phương án này giữ đúng BẢN CHẤT của residual action model (một hàm hiệu chỉnh cộng vào
action của policy) nhưng giảm dung lượng mô hình xuống 3 hệ số dùng chung 7 khớp:

    delta_j = wq * qd_j + wp * (q_ref - q)_j + wde * (qd_ref - qd)_j

Ba hệ số được CHỌN BẰNG TÌM KIẾM TRÊN CHỈ SỐ CLOSED-LOOP (không dùng nhãn one-step),
trên tập train seed 0,1,2; đánh giá độc lập trên seed 3,4 (held-out).

Cách dùng:
    python scripts/04_fit_linear_residual.py            # lưới thô
    python scripts/04_fit_linear_residual.py --refine   # tinh chỉnh quanh điểm tốt
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asapmini import experiment as X, metrics, residual

TRAIN_SEEDS = [0, 1, 2]
VAL_SEEDS = [3, 4]
COARSE = {"wq": [0.0, 4.0], "wp": [0.0, 10.0, 20.0], "wde": [0.0, 6.0, 12.0]}
REFINE = {"wq": [-2.0, 0.0], "wp": [6.0, 10.0, 14.0], "wde": [0.0, 3.0]}


def mean_metric(cfg, seeds, params):
    vals = []
    for s in seeds:
        src = X.run_source(cfg, s)
        tgt = X.run_target_residual(cfg, s, params)
        vals.append(metrics.compute_errors(src, tgt, cfg["dt"])["E_mpjpe_m"])
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refine", action="store_true")
    args = ap.parse_args()

    cfg = X.load_config()
    grid = REFINE if args.refine else COARSE
    results = []
    best = (None, 1e9)
    for wq, wp, wde in itertools.product(grid["wq"], grid["wp"], grid["wde"]):
        params = residual.linear_params({"wq": wq, "wp": wp, "wde": wde})
        v = mean_metric(cfg, TRAIN_SEEDS, params)
        results.append({"wq": wq, "wp": wp, "wde": wde, "train_E_mpjpe_m": v})
        if v < best[1]:
            best = ({"wq": wq, "wp": wp, "wde": wde}, v)
        print(f"wq={wq:6.1f} wp={wp:6.1f} wde={wde:6.1f} -> E_mpjpe={v*1000:7.2f} mm", flush=True)

    coef, _ = best
    print("\nTốt nhất trên train:", coef, flush=True)

    base_train = mean_metric(cfg, TRAIN_SEEDS, None)
    base_val = mean_metric(cfg, VAL_SEEDS, None)
    lin_train = mean_metric(cfg, TRAIN_SEEDS, residual.linear_params(coef))
    lin_val = mean_metric(cfg, VAL_SEEDS, residual.linear_params(coef))

    name = "linear_residual_refined.json" if args.refine else "linear_residual.json"
    payload = {
        "config": cfg,
        "stage": "refine" if args.refine else "coarse",
        "grid": results,
        "best_coef": coef,
        "train_seeds": TRAIN_SEEDS,
        "val_seeds": VAL_SEEDS,
        "train": {"baseline_mm": base_train * 1000, "residual_mm": lin_train * 1000,
                  "reduction_pct": metrics.reduction_pct(base_train, lin_train)},
        "validation": {"baseline_mm": base_val * 1000, "residual_mm": lin_val * 1000,
                       "reduction_pct": metrics.reduction_pct(base_val, lin_val)},
    }
    X.save_json(X.ROOT / "results" / name, payload)
    print(f"\ntrain     : {base_train*1000:7.2f} -> {lin_train*1000:7.2f} mm "
          f"({metrics.reduction_pct(base_train, lin_train):+.1f}%)")
    print(f"held-out  : {base_val*1000:7.2f} -> {lin_val*1000:7.2f} mm "
          f"({metrics.reduction_pct(base_val, lin_val):+.1f}%)")
    print(f"Đã lưu results/{name}")


if __name__ == "__main__":
    main()
