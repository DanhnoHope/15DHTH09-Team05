"""Bước 1: chạy BASELINE và phân rã nguồn gốc sai số.

Ba cấu hình cho mỗi seed:
  S        : MuJoCo C  + tham số GỐC      -> mốc tham chiếu ("thực tế giả lập")
  P_only   : MuJoCo C  + tham số LỆCH     -> chỉ lỗi do tham số vật lý
  T_base   : MJX       + tham số LỆCH     -> baseline thực sự (không residual)

Lưu: results/trajectories/*.npz và results/baseline_metrics.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asapmini import experiment as X

METRIC_KEYS = ["E_g_mpjpe_m", "E_mpjpe_m", "E_vel_mps", "E_acc_mps2",
               "E_joint_vs_expert_rad", "E_joint_vs_ref_target_rad",
               "min_pelvis_z_m"]


def main():
    cfg = X.load_config()
    seeds = cfg["seeds"]
    out_dir = X.ROOT / "results"
    (out_dir / "trajectories").mkdir(parents=True, exist_ok=True)

    rows_p, rows_t = [], []
    for s in seeds:
        src = X.run_source(cfg, s)
        X.save_traj(out_dir / "trajectories" / f"source_seed{s}.npz", src)

        pon = X.run_params_only(cfg, s)
        X.save_traj(out_dir / "trajectories" / f"params_only_seed{s}.npz", pon)
        m_p = X.evaluate_pair(src, pon, cfg)
        m_p["seed"] = s
        rows_p.append(m_p)

        tgt = X.run_target_baseline(cfg, s)
        X.save_traj(out_dir / "trajectories" / f"target_baseline_seed{s}.npz", tgt)
        m_t = X.evaluate_pair(src, tgt, cfg)
        m_t["seed"] = s
        rows_t.append(m_t)

        print(f"seed {s}: S ok | P_only E_mpjpe={m_p['E_mpjpe_m']*1000:.2f} mm | "
              f"T_base E_mpjpe={m_t['E_mpjpe_m']*1000:.2f} mm")

    summary_p = X.metrics.summarize_runs(rows_p) if hasattr(X, "metrics") else None
    from asapmini import metrics
    summary_p = metrics.summarize_runs(rows_p)
    summary_t = metrics.summarize_runs(rows_t)

    payload = {
        "config": cfg,
        "seeds": seeds,
        "per_seed_params_only": rows_p,
        "per_seed_target_baseline": rows_t,
        "summary_params_only": summary_p,
        "summary_target_baseline": summary_t,
        "engine_difference_note": (
            "Chênh lệch engine thuần (MJX vs MuJoCo C, cùng tham số gốc) được đo riêng "
            "trong script 06_verify_consistency.py để tách khỏi sai lệch do tham số."
        ),
    }
    X.save_json(out_dir / "baseline_metrics.json", payload)

    print("\n=== TÓM TẮT (mean ± std trên các seed) ===")
    hdr = f"{'metric':28s} {'P_only':>18s} {'T_baseline':>18s}"
    print(hdr)
    for k in METRIC_KEYS:
        a, b = summary_p[k], summary_t[k]
        print(f"{k:28s} {a['mean']:9.5f}±{a['std']:7.5f} {b['mean']:9.5f}±{b['std']:7.5f}")


if __name__ == "__main__":
    main()
