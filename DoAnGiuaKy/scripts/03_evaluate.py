"""Bước 3: đánh giá BASELINE vs RESIDUAL trên cùng task, cùng seed, cùng metric.

Cách dùng:
    python scripts/03_evaluate.py --model linear   # residual tuyến tính (khuyến nghị)
    python scripts/03_evaluate.py --model mlp      # residual MLP (kết quả âm, để đối chiếu)

Lưu:
  results/eval_<model>.json              (số liệu từng seed + tổng hợp + mức giảm %)
  results/trajectories/res_<model>_seed*.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asapmini import experiment as X, metrics, residual, train as T

METRIC_KEYS = ["E_g_mpjpe_m", "E_mpjpe_m", "E_vel_mps", "E_vel_rmse_mps",
               "E_acc_mps2", "E_joint_vs_expert_rad", "E_joint_vs_ref_target_rad"]


def load_residual(model: str):
    if model == "mlp":
        obj = X.load_json(X.ROOT / "results" / "residual_params.json")
        return T.params_from_json(obj), obj["meta"]
    path = X.ROOT / "results" / "linear_residual_refined.json"
    if not path.exists():
        path = X.ROOT / "results" / "linear_residual.json"
    obj = X.load_json(path)
    return residual.linear_params(obj["best_coef"]), {
        "type": "linear", "coef": obj["best_coef"],
        "source_file": str(path.relative_to(X.ROOT)),
        "expr": "delta_j = wq*qd_j + wp*(q_ref-q)_j + wde*(qd_ref-qd)_j",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["linear", "mlp"], default="linear")
    args = ap.parse_args()

    cfg = X.load_config()
    params, meta = load_residual(args.model)
    print("Residual:", args.model, meta)

    out = X.ROOT / "results"
    (out / "trajectories").mkdir(parents=True, exist_ok=True)

    rows_base, rows_res = [], []
    for s in cfg["seeds"]:
        src = X.run_source(cfg, s)
        base = X.run_target_baseline(cfg, s)
        res = X.run_target_residual(cfg, s, params)
        # lưu cả ba quỹ đạo của CÙNG lần chạy để kiểm tra nhất quán chính xác
        X.save_traj(out / "trajectories" / f"source_seed{s}.npz", src)
        X.save_traj(out / "trajectories" / f"target_baseline_seed{s}.npz", base)
        X.save_traj(out / "trajectories" / f"res_{args.model}_seed{s}.npz", res)

        mb = X.evaluate_pair(src, base, cfg); mb["seed"] = s
        mr = X.evaluate_pair(src, res, cfg); mr["seed"] = s
        mb["success"] = metrics.success(mb, cfg["posture_threshold_m"], cfg["fall_height_m"])
        mr["success"] = metrics.success(mr, cfg["posture_threshold_m"], cfg["fall_height_m"])
        rows_base.append(mb); rows_res.append(mr)
        print(f"seed {s}: baseline E_mpjpe={mb['E_mpjpe_m']*1000:6.2f} mm -> "
              f"residual {mr['E_mpjpe_m']*1000:6.2f} mm "
              f"({metrics.reduction_pct(mb['E_mpjpe_m'], mr['E_mpjpe_m']):+7.1f}%), "
              f"min_z {mb['min_pelvis_z_m']:.2f}->{mr['min_pelvis_z_m']:.2f}")

    sb = metrics.summarize_runs(rows_base, METRIC_KEYS)
    sr = metrics.summarize_runs(rows_res, METRIC_KEYS)
    reduction = {k: metrics.reduction_pct(sb[k]["mean"], sr[k]["mean"]) for k in METRIC_KEYS}

    succ = {
        "no_fall": {"baseline": float(np.mean([r["success"]["success_no_fall"] for r in rows_base])),
                    "residual": float(np.mean([r["success"]["success_no_fall"] for r in rows_res]))},
        "posture": {"baseline": float(np.mean([r["success"]["success_posture"] for r in rows_base])),
                    "residual": float(np.mean([r["success"]["success_posture"] for r in rows_res])),
                    "threshold_m": cfg["posture_threshold_m"]},
    }

    payload = {"config": cfg, "residual_meta": meta,
               "per_seed_baseline": rows_base, "per_seed_residual": rows_res,
               "summary_baseline": sb, "summary_residual": sr,
               "reduction_pct": reduction, "success_rate": succ}
    X.save_json(out / f"eval_{args.model}.json", payload)

    print("\n=== SO SÁNH (mean ± std trên các seed) ===")
    print(f"{'metric':30s} {'baseline':>22s} {'residual':>22s} {'giảm %':>8s}")
    for k in METRIC_KEYS:
        print(f"{k:30s} {sb[k]['mean']:12.6f}±{sb[k]['std']:.6f} "
              f"{sr[k]['mean']:12.6f}±{sr[k]['std']:.6f} {reduction[k]:8.1f}")
    print(f"\nSuccess (no fall)      : {succ['no_fall']['baseline']:.0%} -> {succ['no_fall']['residual']:.0%}")
    print(f"Success (posture<{cfg['posture_threshold_m']*1000:.0f}mm): "
          f"{succ['posture']['baseline']:.0%} -> {succ['posture']['residual']:.0%}")
    print(f"\nĐã lưu results/eval_{args.model}.json")


if __name__ == "__main__":
    main()
