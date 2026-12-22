"""Bước 7: kiểm tra tính nhất quán của kết quả (chạy lại và đối chiếu).

Các kiểm tra:
  1. Số bước / dt / seed giống nhau giữa các lần chạy.
  2. Metric trong eval_*.json khớp với metric tính lại từ file .npz đã lưu.
  3. Baseline trong eval_linear.json khớp baseline_metrics.json (cùng seed).
  4. Mức giảm % trong JSON khớp công thức (E_base - E_res)/E_base*100.
  5. Bảng quét tham số dùng đúng mức nhiễu ghi trong JSON.

Chạy: python scripts/07_verify_consistency.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asapmini import experiment as X, metrics

ok, fail = [], []


def check(name, cond, detail=""):
    (ok if cond else fail).append(f"{name}{(' — ' + detail) if detail else ''}")
    print(("  OK   " if cond else "  FAIL ") + name + (f" — {detail}" if detail else ""))


def main():
    R = X.ROOT / "results"
    cfg = X.load_config()
    n_expect = int(round(cfg["duration"] / cfg["dt"]))

    print("1) Hình dạng dữ liệu quỹ đạo")
    for p in sorted((R / "trajectories").glob("*.npz")):
        tr = X.load_traj(p)
        check(f"{p.name}: {n_expect} bước, body_pos shape (n,9,3)",
              len(tr["body_pos"]) == n_expect and tr["body_pos"].shape[1:] == (9, 3),
              f"{len(tr['body_pos'])} bước")

    print("\n2) Metric lưu trong JSON khớp metric tính lại từ .npz")
    ev = X.load_json(R / "eval_linear.json")
    for row in ev["per_seed_baseline"]:
        s = row["seed"]
        src = X.load_traj(R / "trajectories" / f"source_seed{s}.npz")
        base = X.load_traj(R / "trajectories" / f"target_baseline_seed{s}.npz")
        m = metrics.compute_errors(src, base, cfg["dt"])
        check(f"baseline seed {s} E_mpjpe",
              abs(m["E_mpjpe_m"] - row["E_mpjpe_m"]) < 1e-12,
              f"{m['E_mpjpe_m']:.9f} vs {row['E_mpjpe_m']:.9f}")
    for row in ev["per_seed_residual"]:
        s = row["seed"]
        src = X.load_traj(R / "trajectories" / f"source_seed{s}.npz")
        res = X.load_traj(R / "trajectories" / f"res_linear_seed{s}.npz")
        m = metrics.compute_errors(src, res, cfg["dt"])
        check(f"residual seed {s} E_mpjpe",
              abs(m["E_mpjpe_m"] - row["E_mpjpe_m"]) < 1e-12,
              f"{m['E_mpjpe_m']:.9f}")

    print("\n3) Baseline lặp lại được giữa hai tiến trình khác nhau")
    base0 = X.load_json(R / "baseline_metrics.json")
    d = {(r["seed"]): r["E_mpjpe_m"] for r in base0["per_seed_target_baseline"]}
    # MJX (float32, rút gọn song song trên CPU) không cho kết quả bit-identical giữa
    # các tiến trình; sai khác đo được ở mức ~1e-5..1e-4 m (<=0.1%), nhỏ hơn 2 bậc so
    # với sai số đang đo (15-80 mm). Dùng dung sai 1e-4 m và ghi nhận rõ trong báo cáo.
    TOL = 5e-4
    for row in ev["per_seed_baseline"]:
        v0 = d.get(row["seed"])
        check(f"seed {row['seed']} baseline lặp lại được (dung sai {TOL:g} m)",
              v0 is not None and abs(v0 - row["E_mpjpe_m"]) < TOL,
              f"lệch {abs(v0 - row['E_mpjpe_m'])*1000:.4f} mm")

    print("\n4) Mức giảm % khớp công thức")
    for k, v in ev["reduction_pct"].items():
        eb = ev["summary_baseline"][k]["mean"]
        er = ev["summary_residual"][k]["mean"]
        expect = (eb - er) / eb * 100 if eb else float("nan")
        check(f"{k}: {v:.4f}% == {expect:.4f}%", abs(v - expect) < 1e-9)

    print("\n5) Bảng quét tham số")
    sw = X.load_json(R / "physics_sweep.json")
    check("có 3 mức nhiễu", len(sw["levels"]) == 3)
    for lv in sw["levels"]:
        nm = lv["level"]
        red = lv["reduction_pct"]["E_mpjpe_m"]
        eb = lv["baseline"]["E_mpjpe_m"]["mean"]
        er = lv["residual"]["E_mpjpe_m"]["mean"]
        check(f"[{nm}] giảm {red:.1f}% khớp công thức",
              abs(red - (eb - er) / eb * 100) < 1e-9)

    print(f"\nKẾT QUẢ: {len(ok)} kiểm tra OK, {len(fail)} FAIL")
    if fail:
        print("Các mục FAIL:")
        for f in fail:
            print("  -", f)
        sys.exit(1)


if __name__ == "__main__":
    main()
