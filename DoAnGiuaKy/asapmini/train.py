"""Huấn luyện residual / delta action model (kiểu ASAP) cho HR-15.

PHƯƠNG PHÁP
-----------
Residual là MLP f_theta(state) -> delta (7 mô-men khớp), cộng vào mô-men PD:

    tau_apply = clip( tau_PD(q, qd, t) + f_theta(state), -300, 300 )

Nhãn delta* được sinh theo TỪNG BƯỚC bằng khớp động lực học một bước:
tại cùng trạng thái s* và cùng mô-men danh nghĩa tau, engine S cho ra gia tốc a_S.
Ta tìm delta sao cho engine T từ trạng thái đó, với mô-men tau + delta, cho ra
gia tốc khớp bằng a_S:

    delta* = argmin_delta || qacc_T(s*, tau + delta) - a_S ||^2

qacc_T là hàm trơn theo delta, nên giải bằng Gauss-Newton với Jacobian J = dqacc/ddelta
xấp xỉ bằng sai phân hữu hạn trung tâm (7 hướng), tức một bước "khớp động lực học".
Sau đó MLP học có giám sát ánh xạ trạng thái -> delta*, và vòng DAgger lặp lại:
chạy engine T với residual hiện tại, lấy trạng thái mới, gán nhãn lại.

SO VỚI ASAP
-----------
- Giống: residual là hàm của trạng thái, cộng vào action của policy, huấn luyện có
  giám sát từ chênh lệch động lực học giữa hai môi trường, dùng horizon ngắn, lặp
  DAgger.
- Khác: ASAP huấn luyện residual đồng thời với policy RL trong simulator khả vi
  (Genesis/Isaac) và tối ưu trực tiếp reward tracking trên horizon ngắn. Ở đây policy
  là PD cố định; nhãn được tính bằng khớp gia tốc một bước + sai phân hữu hạn thay vì
  lan truyền gradient qua bộ giải (MJX dùng lax.while_loop trong solver nên
  reverse-mode autodiff cho gradient NaN — đã kiểm chứng, xem báo cáo).
- Đây KHÔNG phải tái lập nguyên văn ASAP.
"""

from __future__ import annotations

import numpy as np

from . import model, reference, residual
from .policy import CTRL_LIMIT, KD, KP


# ------------------------------------------------------------------ engine T: 1 bước

def make_step_fn(xml: str, duration: float):
    """Trả về hàm jit nhận batch (ctrl, qpos0, qvel0, k0) -> (qacc, qpos, qvel)."""
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx

    m = mujoco.MjModel.from_xml_string(xml)
    mx = mjx.put_model(m)
    dt = float(m.opt.timestep)
    n_all = int(round(duration / dt))
    qpos_adr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
    dof_adr = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
    AD = jnp.asarray(dof_adr)
    dtj = jnp.float32(dt)

    def one(ctrl, qpos0, qvel0, k0):
        dx = mjx.make_data(mx).replace(qpos=qpos0, qvel=qvel0, ctrl=ctrl,
                                       time=k0 * dtj)
        dx = mjx.step(mx, dx)
        return dx.qacc[AD], dx.qpos, dx.qvel

    step_v = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0)))
    return step_v, {"dt": dt, "n_all": n_all, "nq": m.nq, "nv": m.nv,
                    "qpos_adr": qpos_adr, "dof_adr": dof_adr, "nu": m.nu}


def solve_onestep_labels(step_v, Q0, V0, K0, TAU, AS, eps: float = 0.5,
                         lam: float = 1e-3, log_every: int = 0) -> np.ndarray:
    """Giải delta* bằng Gauss-Newton trên khớp gia tốc một bước."""
    import jax.numpy as jnp

    B, nu = TAU.shape
    eye = np.eye(nu)
    Qr = np.repeat(Q0, nu + 1, axis=0)
    Vr = np.repeat(V0, nu + 1, axis=0)
    Kr = np.repeat(K0, nu + 1, axis=0)
    ctrl = np.concatenate([TAU.reshape(B, 1, nu),
                           TAU[:, None, :] + eps * eye.reshape(1, nu, nu)],
                          axis=1).reshape(B * (nu + 1), nu)
    qacc, _, _ = step_v(jnp.asarray(ctrl, np.float32),
                        jnp.asarray(Qr, np.float32),
                        jnp.asarray(Vr, np.float32),
                        jnp.asarray(Kr, np.int32))
    qacc = np.asarray(qacc).reshape(B, nu + 1, nu)
    a0 = qacc[:, 0, :]
    J = (qacc[:, 1:, :] - a0[:, None, :]) / eps      # [B, nu, nu]: dqacc_i/ddelta_j
    r = AS - a0                                      # [B, nu]
    # (J^T J + lam*I) delta = J^T r
    JT = np.transpose(J, (0, 2, 1))
    scale = np.trace(JT @ J, axis1=1, axis2=2) / nu
    A = JT @ J + (lam * scale + 1e-6)[:, None, None] * np.eye(nu)[None]
    b = np.einsum("bij,bi->bj", JT, r)
    delta = np.linalg.solve(A, b[..., None])[..., 0]
    delta = np.clip(delta, -residual.DELTA_SCALE, residual.DELTA_SCALE)
    if log_every:
        resid_before = np.linalg.norm(r, axis=1).mean()
        resid_after = np.linalg.norm(
            np.einsum("bij,bj->bi", J, delta) - r, axis=1).mean()
        print(f"    one-step fit: |r| trước = {resid_before:.3f}, "
              f"sau = {resid_after:.3f} rad/s^2, |delta| = {np.mean(np.abs(delta)):.2f} N*m")
    return delta


# ------------------------------------------------------------------ MLP fitting

state_features = residual.state_features


def fit_mlp(feats: np.ndarray, labels: np.ndarray, params, epochs: int = 400,
            lr: float = 3e-3, batch: int = 128, seed: int = 0, log=print):
    """Hồi quy có giám sát f_theta(feats) ~ labels (chỉ gradient qua MLP).

    Chuẩn hoá đặc trưng (zero-mean, unit-variance) rồi GẤP phép chuẩn hoá vào lớp
    đầu tiên, để lúc triển khai không cần thêm bước tiền xử lý nào.
    """
    import jax
    import jax.numpy as jnp

    mu = feats.mean(axis=0)
    sd = feats.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    F = jnp.asarray((feats - mu) / sd, np.float32)
    Y = jnp.asarray(labels / residual.DELTA_SCALE, np.float32)
    n = F.shape[0]
    rng = np.random.default_rng(seed)

    def loss(params, fb, yb):
        pred = residual.apply_mlp(params, fb) / residual.DELTA_SCALE
        return jnp.mean((pred - yb) ** 2)

    gradf = jax.jit(jax.grad(loss))
    lossj = jax.jit(loss)
    m1 = jax.tree_util.tree_map(jnp.zeros_like, params)
    v1 = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, t = 0.9, 0.999, 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            idx = jnp.asarray(perm[s:s + batch])
            g = gradf(params, F[idx], Y[idx])
            t += 1
            m1 = jax.tree_util.tree_map(lambda mm, gg: b1 * mm + (1 - b1) * gg, m1, g)
            v1 = jax.tree_util.tree_map(lambda vv, gg: b2 * vv + (1 - b2) * gg ** 2, v1, g)
            mh = jax.tree_util.tree_map(lambda mm: mm / (1 - b1 ** t), m1)
            vh = jax.tree_util.tree_map(lambda vv: vv / (1 - b2 ** t), v1)
            params = jax.tree_util.tree_map(
                lambda p, m_, v_: p - lr * m_ / (jnp.sqrt(v_) + 1e-8), params, mh, vh)
        if ep % 150 == 0 or ep == epochs - 1:
            log(f"    mlp epoch {ep:3d}: loss={float(lossj(params, F, Y)):.6e} "
                f"(RMSE={np.sqrt(float(lossj(params, F, Y))) * residual.DELTA_SCALE:.2f} N*m)")
    # gấp chuẩn hoá vào lớp 1: h = feats_norm @ W1 + b1  ->  h = feats @ W1' + b1'
    W1 = np.asarray(params["l1"]["W"])
    b1v = np.asarray(params["l1"]["b"])
    W1_new = W1 / sd[:, None]
    b1_new = b1v - (mu / sd) @ W1
    params = dict(params)
    params["l1"] = {"W": jnp.asarray(W1_new.astype(np.float32)),
                    "b": jnp.asarray(b1_new.astype(np.float32))}
    return params


# ------------------------------------------------------------------- main train

def train_residual(cfg: dict, source_trajs: dict, rounds: int = 3,
                   n_states: int = 400, epochs: int = 250, seed: int = 0, log=print):
    """Huấn luyện residual theo vòng lặp DAgger."""
    from . import experiment as X

    xml = model.build_mjcf(model.perturbed_params(**cfg["perturbation"]))
    step_v, info = make_step_fn(xml, cfg["duration"])
    n_all, dt, duration = info["n_all"], info["dt"], cfg["duration"]
    qa, va, nu = info["qpos_adr"], info["dof_adr"], info["nu"]

    params = residual.init_params(seed)
    rng = np.random.default_rng(seed)
    history = []

    for r in range(rounds):
        starts = []
        per_source = max(1, n_states // (2 * len(source_trajs)))
        for s, src in source_trajs.items():
            tgt = src if r == 0 else X.run_target_residual(cfg, s, params)
            for k in rng.integers(1, n_all - 2, size=per_source):
                starts.append((s, int(k), tgt))
            for k in rng.integers(1, n_all - 2, size=per_source):
                starts.append((s, int(k), src))

        Q0 = np.stack([p[2]["qpos_full"][p[1]] for p in starts])
        V0 = np.stack([p[2]["qvel_full"][p[1]] for p in starts])
        K0 = np.array([p[1] for p in starts], np.int32)
        TAU = np.stack([p[2]["ctrl"][p[1]] for p in starts])
        # gia tốc thực tế của engine S tại bước k (sai phân vận tốc)
        AS = np.stack([(source_trajs[p[0]]["qvel_full"][p[1] + 1][va]
                        - source_trajs[p[0]]["qvel_full"][p[1]][va]) / dt
                       for p in starts])

        labels = np.zeros((len(starts), nu))
        chunk = 128
        for s0 in range(0, len(starts), chunk):
            sl = slice(s0, min(s0 + chunk, len(starts)))
            labels[sl] = solve_onestep_labels(
                step_v, Q0[sl], V0[sl], K0[sl], TAU[sl], AS[sl],
                log_every=1 if (s0 == 0 and r == 0) else 0)

        feats = np.stack([state_features(Q0[i][qa], V0[i][va], K0[i] * dt, duration,
                                         Q0[i], V0[i]) for i in range(len(starts))])
        params = fit_mlp(feats, labels, params, epochs=epochs, seed=seed + r, log=log)

        hist = {"round": r, "n_states": len(starts),
                "mean_abs_label": float(np.mean(np.abs(labels))),
                "std_abs_label": float(np.std(np.abs(labels))),
                "max_abs_label": float(np.max(np.abs(labels)))}
        history.append(hist)
        log(f"  round {r}: mean |delta*| = {hist['mean_abs_label']:.2f} N*m "
            f"(std {hist['std_abs_label']:.2f}, max {hist['max_abs_label']:.2f})")

    meta = {"history": history, "rounds": rounds, "n_states": n_states,
            "epochs": epochs, "delta_scale": residual.DELTA_SCALE,
            "label_method": "one-step acceleration matching (Gauss-Newton, finite-diff Jacobian)",
            "n_params": int(sum(np.asarray(x).size for l in params.values()
                                for x in l.values()))}
    return params, meta


def params_to_json(params, meta: dict) -> dict:
    return {"meta": meta,
            "params": {k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()}
                       for k, v in params.items()}}


def params_from_json(obj: dict):
    import jax.numpy as jnp

    return {k: {kk: jnp.asarray(np.asarray(vv, dtype=np.float32)) for kk, vv in v.items()}
            for k, v in obj["params"].items()}
