"""Bước 8: phân rã nguồn gốc sai số giữa hai môi trường.

Đo bốn cấu hình trên cùng 5 seed, cùng policy, cùng reference:
  (a) S            = MuJoCo C + tham số GỐC          -> mốc tham chiếu
  (b) E_engine     = MJX      + tham số GỐC          -> chỉ do khác hiện thực engine
  (c) E_params     = MuJoCo C + tham số LỆCH         -> chỉ do khác tham số vật lý
  (d) T_baseline   = MJX      + tham số LỆCH         -> lệch tổng hợp (baseline)
  (e) T_residual   = MJX      + tham số LỆCH + residual

Lưu: results/error_decomposition.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asapmini import experiment as X, metrics, model, residual, rollout

KEYS = ["E_g_mpjpe_m", "E_mpjpe_m", "E_vel_mps", "E_acc_mps2"]


def main():
    cfg = X.load_config()
    lin = X.load_json(X.ROOT / "results" / "linear_residual_refined.json") \
        if (X.ROOT / "results" / "linear_residual_refined.json").exists() \
        else X.load_json(X.ROOT / "results" / "linear_residual.json")
    params = residual.linear_params(lin["best_coef"])

    xml_true = model.build_mjcf(model.TRUE_PARAMS)
    xml_pert = model.build_mjcf(model.perturbed_params(**cfg["perturbation"]))

    acc = {"engine_only": [], "params_only": [], "target_baseline": [],
           "target_residual": [], "max_body_diff_engine_only": []}
    for s in cfg["seeds"]:
        src = X.run_source(cfg, s)
        q0, v0 = X.make_initial_state(s, xml_true)

        mjx_true = rollout.rollout_mjx(xml_true, cfg["duration"], qpos0=q0, qvel0=v0)
        pon = X.run_params_only(cfg, s)
        base = X.run_target_baseline(cfg, s)
        res = X.run_target_residual(cfg, s, params)

        for name, tr in [("engine_only", mjx_true), ("params_only", pon),
                         ("target_baseline", base), ("target_residual", res)]:
            acc[name].append(metrics.compute_errors(src, tr, cfg["dt"]))
        acc["max_body_diff_engine_only"].append(
            float(np.max(np.abs(mjx_true["body_pos"] - src["body_pos"]))))
        print(f"seed {s}: engine-only {acc['engine_only'][-1]['E_mpjpe_m']*1000:.3f} mm | "
              f"params-only {pon and acc['params_only'][-1]['E_mpjpe_m']*1000:.2f} mm | "
              f"both {acc['target_baseline'][-1]['E_mpjpe_m']*1000:.2f} mm | "
              f"residual {acc['target_residual'][-1]['E_mpjpe_m']*1000:.2f} mm")

    out = {}
    for name, rows in acc.items():
        if name == "max_body_diff_engine_only":
            out[name] = {"mean_m": float(np.mean(rows)), "max_m": float(np.max(rows))}
        else:
            out[name] = metrics.summarize_runs(rows, KEYS)

    payload = {"config": cfg, "coef": lin["best_coef"], "results": out,
               "note": ("engine_only: MJX vs MuJoCo C với CÙNG tham số gốc -> đo phần "
                        "sai lệch thuần do hiện thực bộ giải. params_only: cùng engine "
                        "MuJoCo C nhưng tham số bị nhiễu -> đo phần do mô hình hoá.")}
    X.save_json(X.ROOT / "results" / "error_decomposition.json", payload)

    print("\n=== PHÂN RÃ (mean trên 5 seed) ===")
    for name in ["engine_only", "params_only", "target_baseline", "target_residual"]:
        v = out[name]
        print(f"{name:16s} E_mpjpe={v['E_mpjpe_m']['mean']*1000:8.3f} mm  "
              f"E_g-mpjpe={v['E_g_mpjpe_m']['mean']*1000:8.3f} mm  "
              f"E_acc={v['E_acc_mps2']['mean']:.4f}")
    print(f"max |body_pos| diff engine-only: {out['max_body_diff_engine_only']['max_m']*1000:.4f} mm")
    print("\nĐã lưu results/error_decomposition.json")


if __name__ == "__main__":
    main()
