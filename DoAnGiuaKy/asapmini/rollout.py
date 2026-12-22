"""Rollout thống nhất cho hai engine.

- rollout_mujoco_c(): engine S, vòng lặp Python trên mujoco.mj_step (chính xác,
  chậm hơn nhưng chỉ chạy một lần để tạo mốc tham chiếu).
- rollout_mjx_scan(): engine T, jax.lax.scan đã jit, nhận thêm tham số MLP residual
  để có thể lan truyền gradient qua toàn bộ quỹ đạo.

Cả hai dùng CHUNG: cùng mô hình, cùng reference, cùng bộ điều khiển PD, cùng dt.
Chỉ khác engine (và bộ tham số vật lý nếu cấu hình như vậy).
"""

from __future__ import annotations

import numpy as np
import mujoco

from . import reference
from .policy import PDController, CTRL_LIMIT

BODY_NAMES = ["pelvis", "torso", "head", "thigh_l", "shin_l", "foot_l",
              "thigh_r", "shin_r", "foot_r"]

_MJX_CACHE: dict = {}


def _index_arrays(m: mujoco.MjModel):
    qpos_adr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)], dtype=int)
    dof_adr = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)], dtype=int)
    body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in BODY_NAMES]
    return qpos_adr, dof_adr, body_ids


def initial_qpos(m: mujoco.MjModel) -> np.ndarray:
    q = np.zeros(m.nq)
    q[2] = 0.78  # pelvis height (m)
    q[3] = 1.0   # quaternion w
    return q


def rollout_mujoco_c(xml: str, duration: float, kp=None, kd=None,
                     delta_fn=None, qpos0=None, qvel0=None) -> dict:
    """Engine S: chạy tuần tự bằng MuJoCo C."""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    qpos_adr, dof_adr, body_ids = _index_arrays(m)
    dt = float(m.opt.timestep)
    n = int(round(duration / dt))

    d.qpos[:] = initial_qpos(m) if qpos0 is None else np.asarray(qpos0, dtype=np.float64)
    if qvel0 is not None:
        d.qvel[:] = np.asarray(qvel0, dtype=np.float64)
    d.qvel[:] = 0.0
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)

    ctrl = PDController(duration, kp=kp, kd=kd)
    out = {k: [] for k in ["time", "q", "qd", "ctrl", "body_pos", "q_ref", "pelvis_z",
                           "qpos_full", "qvel_full"]}
    for k in range(n):
        t = k * dt
        q = d.qpos[qpos_adr].copy()
        qd = d.qvel[dof_adr].copy()
        delta = (None if delta_fn is None
                 else delta_fn(t, q, qd, d.qpos.copy(), d.qvel.copy()))
        tau = ctrl(t, q, qd, delta)
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)
        out["time"].append(t)
        out["q"].append(q)
        out["qd"].append(qd)
        out["ctrl"].append(np.asarray(tau, dtype=np.float64))
        out["body_pos"].append(d.xpos[body_ids].copy())
        out["q_ref"].append(reference.q_ref(t, duration))
        out["pelvis_z"].append(float(d.xpos[body_ids[0], 2]))
        out["qpos_full"].append(d.qpos.copy())
        out["qvel_full"].append(d.qvel.copy())
    return {k: np.asarray(v) for k, v in out.items()}


# ---------------------------------------------------------------- MJX / JAX

def make_mjx_rollout_fn(xml: str, duration: float, kp=None, kd=None,
                        use_residual: bool = False):
    """Trả về hàm jit: (params_residual, qpos0, qvel0, k0) -> trajectory.

    Kết quả được cache theo (xml, duration, gains, use_residual) để tránh biên dịch
    lại jit nhiều lần trong cùng một tiến trình.
    """
    key = (hash(xml), float(duration), use_residual,
           None if kp is None else tuple(np.round(kp, 6)),
           None if kd is None else tuple(np.round(kd, 6)))
    cached = _MJX_CACHE.get(key)
    if cached is not None:
        return cached
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    m = mujoco.MjModel.from_xml_string(xml)
    mx = mjx.put_model(m)
    qpos_adr, dof_adr, body_ids = _index_arrays(m)
    dt = float(m.opt.timestep)
    n = int(round(duration / dt))

    ctrl_ = PDController(duration, kp=kp, kd=kd)
    KP = jnp.asarray(ctrl_.kp, dtype=jnp.float32)
    KD = jnp.asarray(ctrl_.kd, dtype=jnp.float32)
    _, QR, QDR = reference.reference_trajectory(duration, dt)
    QR = jnp.asarray(QR, dtype=jnp.float32)
    QDR = jnp.asarray(QDR, dtype=jnp.float32)
    AQ, AD, BI = jnp.asarray(qpos_adr), jnp.asarray(dof_adr), jnp.asarray(body_ids)

    from .residual import apply_mlp, state_features_jax

    @jax.jit
    def rollout(params, qpos0, qvel0, k0):
        dx = mjx.make_data(mx)
        dx = dx.replace(qpos=qpos0, qvel=qvel0,
                        ctrl=jnp.zeros(m.nu, dtype=jnp.float32),
                        time=jnp.float32(k0 * dt))

        def body(carry, k):
            dx_ = carry
            q = dx_.qpos[AQ]
            qd = dx_.qvel[AD]
            tau = KP * (QR[k] - q) + KD * (QDR[k] - qd)
            if use_residual:
                feats = state_features_jax(q, qd, QR[k], QDR[k], k, dt, duration,
                                           dx_.qpos, dx_.qvel)
                tau = tau + apply_mlp(params, feats)
            tau = jnp.clip(tau, -CTRL_LIMIT, CTRL_LIMIT)
            dx_ = mjx.step(mx, dx_.replace(ctrl=tau))
            return dx_, (q, qd, tau, dx_.xpos[BI], QR[k], dx_.qpos, dx_.qvel)

        dx, (q, qd, tau, bp, qrs, qpf, qvf) = jax.lax.scan(
            body, dx, jnp.arange(n, dtype=jnp.int32) + k0)
        return {"q": q, "qd": qd, "ctrl": tau, "body_pos": bp, "q_ref": qrs,
                "pelvis_z": bp[:, 0, 2], "qpos_full": qpf, "qvel_full": qvf}

    _MJX_CACHE[key] = (rollout, n, dt, qpos_adr, dof_adr, m)
    return rollout, n, dt, qpos_adr, dof_adr, m

def rollout_mjx(xml: str, duration: float, kp=None, kd=None,
                res_params=None, qpos0=None, qvel0=None, k0=0) -> dict:
    """Engine T: chạy bằng MJX (jax.lax.scan, đã jit)."""
    import jax
    import jax.numpy as jnp
    import mujoco

    rollout, n, dt, qpos_adr, dof_adr, m = make_mjx_rollout_fn(
        xml, duration, kp=kp, kd=kd, use_residual=res_params is not None)
    if qpos0 is None:
        qpos0 = initial_qpos(m)
    if qvel0 is None:
        qvel0 = np.zeros(m.nv)
    res = rollout(res_params, jnp.asarray(qpos0, dtype=jnp.float32),
                  jnp.asarray(qvel0, dtype=jnp.float32), jnp.int32(k0))
    res = {k: np.asarray(v, dtype=np.float64) for k, v in res.items()}
    res["time"] = k0 * dt + np.arange(n) * dt
    return res
