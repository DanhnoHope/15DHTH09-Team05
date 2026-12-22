"""Bước 6: vẽ biểu đồ so sánh Baseline vs Residual từ số liệu đã lưu.

Đầu vào: results/trajectories/*.npz, results/eval_*.json, results/physics_sweep.json
Đầu ra : figures/*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from asapmini import experiment as X, metrics

FIG = X.ROOT / "figures"
FIG.mkdir(exist_ok=True)
C_SRC, C_BASE, C_RES = "#444444", "#d1495b", "#2e86ab"


def style(ax, title, xlabel, ylabel, legend=True):
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=8)


def fig_trajectory(seed=0):
    src = X.load_traj(X.ROOT / "results" / "trajectories" / f"source_seed{seed}.npz")
    base = X.load_traj(X.ROOT / "results" / "trajectories" / f"target_baseline_seed{seed}.npz")
    res = X.load_traj(X.ROOT / "results" / "trajectories" / f"res_linear_seed{seed}.npz")
    t = src["time"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for tr, lb, c in [(src, "Engine S (tham chiếu)", C_SRC),
                      (base, "Engine T baseline", C_BASE),
                      (res, "Engine T + residual", C_RES)]:
        axes[0].plot(t, tr["pelvis_z"], label=lb, color=c, lw=1.6)
        axes[1].plot(t, tr["q"][:, 2], label=lb, color=c, lw=1.6)
    axes[0].axhline(0.55, ls="--", lw=1, color="gray")
    axes[0].text(0.2, 0.57, "ngưỡng ngã", fontsize=7, color="gray")
    style(axes[0], "Độ cao gốc (pelvis) theo thời gian", "thời gian (s)", "z (m)")
    style(axes[1], "Góc khớp gối trái", "thời gian (s)", "góc (rad)")
    fig.suptitle(f"Squat-stand, seed {seed}: engine T lệch khỏi engine S, residual kéo về",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_trajectory.png", dpi=160)
    plt.close(fig)


def fig_error_over_time(seed=0):
    src = X.load_traj(X.ROOT / "results" / "trajectories" / f"source_seed{seed}.npz")
    base = X.load_traj(X.ROOT / "results" / "trajectories" / f"target_baseline_seed{seed}.npz")
    res = X.load_traj(X.ROOT / "results" / "trajectories" / f"res_linear_seed{seed}.npz")
    t = src["time"]

    def err(tr):
        pe = src["body_pos"][:, 1:, :] - src["body_pos"][:, :1, :]
        pt = tr["body_pos"][:, 1:, :] - tr["body_pos"][:, :1, :]
        return np.linalg.norm(pt - pe, axis=2).mean(axis=1) * 1000

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(t, err(base), color=C_BASE, lw=1.5, label="baseline (không residual)")
    ax.plot(t, err(res), color=C_RES, lw=1.5, label="có residual")
    style(ax, f"Sai số vị trí body root-relative theo thời gian (seed {seed})",
          "thời gian (s)", "sai số (mm)")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_error_over_time.png", dpi=160)
    plt.close(fig)


def fig_metric_bars(model="linear"):
    ev = X.load_json(X.ROOT / "results" / f"eval_{model}.json")
    sb, sr = ev["summary_baseline"], ev["summary_residual"]
    items = [("E_g_mpjpe_m", "E_g-mpjpe\n(mm)", 1000),
             ("E_mpjpe_m", "E_mpjpe\n(mm)", 1000),
             ("E_vel_mps", "E_vel\n(m/s)", 1),
             ("E_acc_mps2", "E_acc\n(m/s²)", 1)]
    labels = [i[1] for i in items]
    b = [sb[k]["mean"] * s for k, _, s in items]
    r = [sr[k]["mean"] * s for k, _, s in items]
    x = np.arange(len(items)); w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - w / 2, b, w, color=C_BASE, label="baseline")
    ax.bar(x + w / 2, r, w, color=C_RES, label="residual")
    top = max(max(b), max(r))
    ax.set_ylim(0, top * 1.28)
    for i, (bb, rr) in enumerate(zip(b, r)):
        fmt = "{:.1f}" if bb > 1 else "{:.3f}"
        ax.text(i - w / 2, bb + top * 0.01, fmt.format(bb), ha="center",
                va="bottom", fontsize=8)
        ax.text(i + w / 2, rr + top * 0.01, fmt.format(rr), ha="center",
                va="bottom", fontsize=8)
        ax.text(i, max(bb, rr) + top * 0.10, f"{(bb - rr) / bb * 100:+.0f}%",
                ha="center", fontsize=9, color="#1b7f3b", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    style(ax, "So sánh 4 chỉ số sai số (trung bình 5 seed)", "", "giá trị")
    fig.tight_layout()
    fig.savefig(FIG / f"fig3_metric_bars_{model}.png", dpi=160)
    plt.close(fig)


def fig_per_seed(model="linear"):
    ev = X.load_json(X.ROOT / "results" / f"eval_{model}.json")
    bp = [r["E_mpjpe_m"] * 1000 for r in ev["per_seed_baseline"]]
    rp = [r["E_mpjpe_m"] * 1000 for r in ev["per_seed_residual"]]
    seeds = [r["seed"] for r in ev["per_seed_baseline"]]
    x = np.arange(len(seeds)); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - w / 2, bp, w, color=C_BASE, label="baseline")
    ax.bar(x + w / 2, rp, w, color=C_RES, label="residual")
    for i, (bb, rr) in enumerate(zip(bp, rp)):
        ax.text(i, max(bb, rr) * 1.03, f"{(bb - rr) / bb * 100:+.0f}%", ha="center",
                fontsize=8, color="#1b7f3b")
    ax.set_xticks(x); ax.set_xticklabels([f"seed {s}" for s in seeds])
    style(ax, "E_mpjpe theo từng seed (mm)", "", "mm")
    fig.tight_layout()
    fig.savefig(FIG / f"fig4_per_seed_{model}.png", dpi=160)
    plt.close(fig)


def fig_sweep():
    p = X.ROOT / "results" / "physics_sweep.json"
    if not p.exists():
        return
    sw = X.load_json(p)
    levels = [r["level"] for r in sw["levels"]]
    base = [r["baseline"]["E_mpjpe_m"]["mean"] * 1000 for r in sw["levels"]]
    res = [r["residual"]["E_mpjpe_m"]["mean"] * 1000 for r in sw["levels"]]
    x = np.arange(len(levels)); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - w / 2, base, w, color=C_BASE, label="baseline")
    ax.bar(x + w / 2, res, w, color=C_RES, label="residual")
    for i, (bb, rr) in enumerate(zip(base, res)):
        ax.text(i, max(bb, rr) * 1.03, f"{(bb - rr) / bb * 100:+.0f}%", ha="center",
                fontsize=9, color="#1b7f3b", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\nmass×{r['perturbation']['mass_scale']}\n"
                        f"fric×{r['perturbation']['friction_scale']}"
                        for l, r in zip(levels, sw["levels"])], fontsize=8)
    style(ax, "Quét mức lệch tham số vật lý: E_mpjpe (mm, trung bình 3 seed)", "", "mm")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_physics_sweep.png", dpi=160)
    plt.close(fig)


def fig_delta_profile(model="linear"):
    """Biên độ hiệu chỉnh delta theo thời gian (seed 0)."""
    res = X.load_traj(X.ROOT / "results" / "trajectories" / f"res_{model}_seed0.npz")
    base = X.load_traj(X.ROOT / "results" / "trajectories" / "target_baseline_seed0.npz")
    d = res["ctrl"] - base["ctrl"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for j, name in [(1, "hip_pitch_l"), (2, "knee_pitch_l")]:
        ax.plot(res["time"], d[:, j], lw=1.4, label=f"δ {name}")
    style(ax, "Hiệu chỉnh δa mà residual cộng vào mô-men PD (seed 0)",
          "thời gian (s)", "δ (N·m)")
    fig.tight_layout()
    fig.savefig(FIG / f"fig6_delta_profile_{model}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_trajectory()
    fig_error_over_time()
    fig_metric_bars("linear")
    fig_per_seed("linear")
    fig_sweep()
    fig_delta_profile()
    for f in sorted(FIG.glob("*.png")):
        print("đã tạo", f.name)
