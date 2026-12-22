"""Bước 5: quét tham số vật lý — residual còn hiệu quả khi mức lệch thay đổi?

Với mỗi mức nhiễu tham số (nhẹ / mặc định / nặng), chạy:
  - engine T baseline (không residual)
  - engine T + residual (dùng hệ số đã fit ở mức mặc định)
trên 3 seed, và so với engine S (tham số gốc).

Mục đích: kiểm tra độ bền của residual khi điều kiện lệch động lực học thay đổi
(yêu cầu "lặp lại thí nghiệm hoặc thay đổi tham số vật lý nếu có thể").

Lưu: results/physics_sweep.json
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asapmini import experiment as X, metrics, residual

SEEDS = [0, 1, 2]
LEVELS = {
    "nhẹ": {"mass_scale": 1.05, "friction_scale": 0.80,
            "damping_scale": 1.3, "armature_scale": 1.4},
    "mặc định": None,   # lấy đúng cấu hình trong config/experiment.json
    "nặng": {"mass_scale": 1.20, "friction_scale": 0.35,
             "damping_scale": 2.4, "armature_scale": 2.8},
}
KEYS = ["E_g_mpjpe_m", "E_mpjpe_m", "E_vel_mps", "E_acc_mps2"]


def main():
    cfg = X.load_config()
    lin = X.load_json(X.ROOT / "results" / "linear_residual_refined.json") \
        if (X.ROOT / "results" / "linear_residual_refined.json").exists() \
        else X.load_json(X.ROOT / "results" / "linear_residual.json")
    coef = lin["best_coef"]
    params = residual.linear_params(coef)
    print("Hệ số residual dùng cho quét:", coef)

    rows = []
    for level, pert in LEVELS.items():
        c = copy.deepcopy(cfg)
        if pert is not None:
            c["perturbation"] = pert
        base_m, res_m = [], []
        for s in SEEDS:
            src = X.run_source(c, s, xml=None)
            base = X.run_target_baseline(c, s)
            res = X.run_target_residual(c, s, params)
            base_m.append(metrics.compute_errors(src, base, c["dt"]))
            res_m.append(metrics.compute_errors(src, res, c["dt"]))
        sb = metrics.summarize_runs(base_m, KEYS)
        sr = metrics.summarize_runs(res_m, KEYS)
        red = {k: metrics.reduction_pct(sb[k]["mean"], sr[k]["mean"]) for k in KEYS}
        rows.append({"level": level, "perturbation": c["perturbation"],
                     "baseline": sb, "residual": sr, "reduction_pct": red})
        print(f"\n[{level}] mass={c['perturbation']['mass_scale']}, "
              f"fric={c['perturbation']['friction_scale']}, "
              f"damp={c['perturbation']['damping_scale']}")
        for k in KEYS:
            print(f"   {k:14s} {sb[k]['mean']*1000 if 'mpjpe' in k else sb[k]['mean']:9.2f} -> "
                  f"{sr[k]['mean']*1000 if 'mpjpe' in k else sr[k]['mean']:9.2f}  "
                  f"({red[k]:+.1f}%)")

    X.save_json(X.ROOT / "results" / "physics_sweep.json",
                {"coef": coef, "seeds": SEEDS, "levels": rows,
                 "note": "E_*_mpjpe tính bằng mét trong JSON; bảng in ra dùng mm."})
    print("\nĐã lưu results/physics_sweep.json")


if __name__ == "__main__":
    main()
