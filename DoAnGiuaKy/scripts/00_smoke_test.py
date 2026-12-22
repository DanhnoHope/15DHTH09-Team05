"""Kiểm tra nhanh: biped đứng vững với PD + squat, và cả hai engine chạy được."""
import sys, time
import numpy as np

sys.path.insert(0, ".")
from asapmini import model, reference
from asapmini import engines as E
from asapmini.policy import PDController

DUR = 4.0
dt = 0.002

for name, params in [("TRUE", model.TRUE_PARAMS), ("PERTURBED", model.perturbed_params())]:
    xml = model.build_mjcf(params)
    eng = E.MujocoEngine(xml)
    ctrl = PDController(DUR)
    obs = eng.reset()
    rows = []
    for k in range(int(DUR / eng.dt)):
        t = k * eng.dt
        obs = eng.step(ctrl(t, obs["q"], obs["qd"]))
        if k % 100 == 0:
            rows.append((round(t, 3), round(float(obs["body_pos"][0, 2]), 4),
                         round(float(obs["body_pos"][0, 0]), 4)))
    print(f"[MuJoCo C | {name}] pelvis z,x:", rows[::4])
    print(f"   final pelvis z = {obs['body_pos'][0,2]:.4f}, x = {obs['body_pos'][0,0]:.4f}, "
          f"fallen={eng.is_fallen()}")

# so sánh nhanh hai engine cùng model TRUE
xml = model.build_mjcf(model.TRUE_PARAMS)
ts = []
for name, cls in [("MuJoCo C", E.MujocoEngine), ("MJX", E.MJXEngine)]:
    t0 = time.time()
    eng = cls(xml)
    ctrl = PDController(DUR)
    obs = eng.reset()
    for k in range(int(DUR / eng.dt)):
        obs = eng.step(ctrl(k * eng.dt, obs["q"], obs["qd"]))
    dt_wall = time.time() - t0
    bp = obs["body_pos"]
    print(f"[{name}] wall={dt_wall:.2f}s  pelvis={np.round(bp[0],4)}  footL={np.round(bp[5],4)} "
          f"head={np.round(bp[2],4)} fallen={eng.is_fallen()}")
    ts.append(bp)
print("body pos max abs diff (MuJoCo vs MJX):", float(np.max(np.abs(ts[0]-ts[1]))))
