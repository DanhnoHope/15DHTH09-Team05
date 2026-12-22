"""Chỉ số sai số dùng cho so sánh Baseline vs Residual.

NGUỒN GỐC ĐỊNH NGHĨA
--------------------
Bài báo ASAP (arXiv:2502.01143) dùng: Success Rate, E_g-mpjpe (global body position
error), E_mpjpe (root-relative MPJPE), E_acc (acceleration error), E_vel (root velocity
error). Các định nghĩa dưới đây là BẢN RÚT GỌN của nhóm cho mô hình biped6, giữ đúng
tinh thần nhưng KHÔNG đồng nhất với con số trong bài báo (khác robot, khác reference,
khác bộ dữ liệu). Không được so số trực tiếp với bảng của bài báo.

Quy ước:
  - "expert" (E) = quỹ đạo của engine S (MuJoCo C, tham số vật lý gốc) với cùng
    policy, cùng reference, cùng seed. Đây là mốc tham chiếu sim2sim.
  - "target" (T) = quỹ đạo của engine T (MJX, tham số lệch, có/không có residual).
  - Hai quỹ đạo cùng dt và cùng số bước nên so sánh theo chỉ số bước là hợp lệ.
"""

from __future__ import annotations

import numpy as np

BODY_NAMES = ["pelvis", "torso", "head", "thigh_l", "shin_l", "foot_l",
              "thigh_r", "shin_r", "foot_r"]


def _accel(pos: np.ndarray, dt: float) -> np.ndarray:
    """Gia tốc xấp xỉ bằng sai phân trung tâm bậc 2."""
    return (pos[2:] - 2.0 * pos[1:-1] + pos[:-2]) / (dt * dt)


def _vel(pos: np.ndarray, dt: float) -> np.ndarray:
    return (pos[2:] - pos[:-2]) / (2.0 * dt)


def compute_errors(exp: dict, tgt: dict, dt: float) -> dict:
    """Tính toàn bộ chỉ số cho một cặp (expert, target).

    exp/tgt: dict có "body_pos" [n,9,3], "q" [n,7], "q_ref" [n,7], "pelvis_z" [n]
    """
    Pe = np.asarray(exp["body_pos"], dtype=np.float64)
    Pt = np.asarray(tgt["body_pos"], dtype=np.float64)
    n = min(len(Pe), len(Pt))
    Pe, Pt = Pe[:n], Pt[:n]

    # --- E_g-mpjpe: sai số vị trí body trong hệ toạ độ toàn cục ---
    d = np.linalg.norm(Pt - Pe, axis=2)            # [n, 9]
    e_g_mpjpe = float(np.mean(d))

    # --- E_mpjpe: bỏ gốc (root-relative), chỉ còn sai số tư thế ---
    Pr_e = Pe - Pe[:, :1, :]
    Pr_t = Pt - Pt[:, :1, :]
    dr = np.linalg.norm(Pr_t - Pr_e, axis=2)       # [n, 9]
    # bỏ body pelvis (luôn bằng 0 sau khi trừ gốc)
    e_mpjpe = float(np.mean(dr[:, 1:]))

    # --- E_vel: sai số vận tốc gốc (pelvis) ---
    ve = _vel(Pe[:, 0, :], dt)
    vt = _vel(Pt[:, 0, :], dt)
    e_vel = float(np.mean(np.linalg.norm(vt - ve, axis=1)))
    e_vel_rmse = float(np.sqrt(np.mean(np.sum((vt - ve) ** 2, axis=1))))

    # --- E_acc: sai số gia tốc body ---
    ae = _accel(Pe, dt)
    at = _accel(Pt, dt)
    e_acc = float(np.mean(np.linalg.norm(at - ae, axis=2)))

    # --- Sai số khớp quỹ đạo khớp mong muốn (reference nominal) ---
    qe = np.asarray(exp["q"], dtype=np.float64)[:n]
    qt = np.asarray(tgt["q"], dtype=np.float64)[:n]
    qr = np.asarray(tgt["q_ref"], dtype=np.float64)[:n]
    e_joint_ref_exp = float(np.sqrt(np.mean((qe - qr) ** 2)))
    e_joint_ref_tgt = float(np.sqrt(np.mean((qt - qr) ** 2)))
    e_joint_exp = float(np.sqrt(np.mean((qt - qe) ** 2)))

    # --- Độ cao gốc: chỉ số phụ trợ, dùng để phát hiện ngã ---
    min_pelvis_z = float(np.min(np.asarray(tgt["pelvis_z"], dtype=np.float64)[:n]))

    return {
        "E_g_mpjpe_m": e_g_mpjpe,
        "E_mpjpe_m": e_mpjpe,
        "E_vel_mps": e_vel,
        "E_vel_rmse_mps": e_vel_rmse,
        "E_acc_mps2": e_acc,
        "E_joint_vs_expert_rad": e_joint_exp,
        "E_joint_vs_ref_target_rad": e_joint_ref_tgt,
        "E_joint_vs_ref_expert_rad": e_joint_ref_exp,
        "min_pelvis_z_m": min_pelvis_z,
        "n_steps": int(n),
    }


def success(metrics: dict, posture_threshold_m: float = 0.05,
            fall_height_m: float = 0.55) -> dict:
    """Success Rate theo hai tiêu chí tường minh.

    success_no_fall  : không ngã trong suốt episode (pelvis z >= fall_height).
    success_posture  : không ngã VÀ E_mpjpe (root-relative) <= posture_threshold.
    """
    no_fall = metrics["min_pelvis_z_m"] >= fall_height_m
    posture = no_fall and metrics["E_mpjpe_m"] <= posture_threshold_m
    return {"success_no_fall": bool(no_fall), "success_posture": bool(posture)}


def reduction_pct(e_base: float, e_resid: float) -> float:
    """Reduction (%) = (E_baseline - E_residual) / E_baseline * 100."""
    if e_base == 0:
        return float("nan")
    return (e_base - e_resid) / e_base * 100.0


def summarize_runs(runs: list[dict], keys=None) -> dict:
    """Tổng hợp nhiều lần chạy: mean, std, min, max cho từng metric."""
    if keys is None:
        keys = [k for k in runs[0].keys() if k != "n_steps"]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        out[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "n": int(len(vals)),
        }
    return out
