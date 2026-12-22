"""Residual / Delta action model (ASAP-style) cho thí nghiệm HR-15.

Ý tưởng (rút từ bài báo ASAP, mục phương pháp):
  Hành động thực thi = hành động danh nghĩa (policy) + delta_a, trong đó
  delta_a = f_theta(state) là một MLP học được, huấn luyện bằng học có giám sát
  qua simulator khả vi để làm cho động lực học của engine T khớp với engine S.

Khác với ASAP: ở đây hành động là mô-men xoắn ở mức khớp (7 chiều) thay vì target
khớp cho 29 DoF của G1; f_theta huấn luyện trên cửa sổ ngắn, không huấn luyện đồng
thời với policy RL.
"""

from __future__ import annotations

import numpy as np

try:  # jax là tuỳ chọn: chỉ cần khi huấn luyện residual
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except Exception:  # pragma: no cover
    jax = None
    jnp = None
    HAS_JAX = False

N_IN = 39   # q(7)+qd(7)+(qr-q)(7)+(qdr-qd)(7)+phase(1)+z(1)+g(3)+v(3)+w(3)
N_HID = 64
N_OUT = 7
DELTA_SCALE = 45.0  # N*m, độ lớn tối đa của hiệu chỉnh (giới hạn thực tế)


def init_params(seed: int = 0):
    """Khởi tạo MLP 29-64-64-7 (tanh)."""
    rng = np.random.default_rng(seed)

    def dense(w, b):
        return {"W": jnp.asarray(w.astype(np.float32)), "b": jnp.asarray(b.astype(np.float32))}

    p = {
        "l1": dense(rng.normal(0, 1 / np.sqrt(N_IN), (N_IN, N_HID)),
                    np.zeros(N_HID)),
        "l2": dense(rng.normal(0, 1 / np.sqrt(N_HID), (N_HID, N_HID)),
                    np.zeros(N_HID)),
        # lớp cuối khởi tạo ~0 để residual bắt đầu từ "không hiệu chỉnh"
        "l3": dense(np.zeros((N_HID, N_OUT)), np.zeros(N_OUT)),
    }
    return p


def apply_mlp(params, feats):
    """Thuận (dùng trong jax.lax.scan). Có thể nhận params=None nếu l3 = 0."""
    import jax.numpy as jnp

    if params is None:
        return jnp.zeros(N_OUT, dtype=jnp.float32)
    if "Wlin" in params:  # residual tuyến tính: delta = feats @ Wlin
        return feats @ params["Wlin"]
    h = jnp.tanh(feats @ params["l1"]["W"] + params["l1"]["b"])
    h = jnp.tanh(h @ params["l2"]["W"] + params["l2"]["b"])
    out = jnp.tanh(h @ params["l3"]["W"] + params["l3"]["b"])
    return DELTA_SCALE * out


def apply_mlp_numpy(params_flat: dict, feats: np.ndarray) -> np.ndarray:
    """Cùng mạng nhưng bằng numpy, cho engine MuJoCo C (delta_fn)."""
    if "Wlin" in params_flat:
        return feats @ params_flat["Wlin"]
    h = np.tanh(feats @ params_flat["l1"]["W"] + params_flat["l1"]["b"])
    h = np.tanh(h @ params_flat["l2"]["W"] + params_flat["l2"]["b"])
    out = np.tanh(h @ params_flat["l3"]["W"] + params_flat["l3"]["b"])
    return DELTA_SCALE * out


def state_features(q, qd, t, duration, qpos_full=None, qvel_full=None):
    """Vector đặc trưng trạng thái (39 chiều). Xem docstring trong train.py."""
    from . import reference

    qr = reference.q_ref(t, duration)
    qdr = reference.qd_ref(t, duration)
    base = [np.asarray(q, dtype=np.float64), np.asarray(qd, dtype=np.float64),
            qr - np.asarray(q), qdr - np.asarray(qd),
            np.asarray([min(max(t / duration, 0.0), 1.0)])]
    if qpos_full is not None and qvel_full is not None:
        qp = np.asarray(qpos_full, dtype=np.float64)
        qv = np.asarray(qvel_full, dtype=np.float64)
        w, x, y, z = qp[3:7]
        # vector trọng lực (0,0,-1) trong hệ toạ độ pelvis
        gx = -2 * (x * z + w * y)
        gy = -2 * (y * z - w * x)
        gz = -(1 - 2 * (x * x + y * y))
        base += [np.asarray([qp[2]]), np.asarray([gx, gy, gz]),
                 qv[0:3].copy(), qv[3:6].copy()]
    return np.concatenate(base)


def state_features_jax(q, qd, qr, qdr, k, dt, duration, qpos_full, qvel_full):
    """Bản JAX của state_features, dùng bên trong jax.lax.scan."""
    import jax.numpy as jnp

    w, x, y, z = qpos_full[3], qpos_full[4], qpos_full[5], qpos_full[6]
    gx = -2 * (x * z + w * y)
    gy = -2 * (y * z - w * x)
    gz = -(1 - 2 * (x * x + y * y))
    phase = jnp.clip(k * dt / duration, 0.0, 1.0)
    return jnp.concatenate([q, qd, qr - q, qdr - qd, phase[None],
                            qpos_full[2:3], jnp.stack([gx, gy, gz]),
                            qvel_full[0:3], qvel_full[3:6]])


def make_delta_fn(params_jax, duration: float):
    """Trả về hàm numpy (t, q, qd, qpos_full, qvel_full) -> delta."""
    np_local = np
    pw = {k: {kk: np_local.asarray(vv) for kk, vv in v.items()}
          for k, v in params_jax.items()}

    def delta_fn(t, q, qd, qpos_full, qvel_full):
        feats = state_features(q, qd, t, duration, qpos_full, qvel_full)
        return apply_mlp_numpy(pw, feats)

    return delta_fn


def linear_params(coef: dict) -> dict:
    """Tạo residual tuyến tính: delta_j = wq*qd_j + wde*(qdr-qd)_j + wp*(qr-q)_j.

    coef = {"wq": .., "wde": .., "wp": ..}
    Trả về dict {"Wlin": [39, 7]} khớp đúng thứ tự đặc trưng của state_features.
    """
    W = np.zeros((N_IN, N_OUT))
    # chỉ số trong vector 39 chiều: q(0:7), qd(7:14), (qr-q)(14:21), (qdr-qd)(21:28)
    for j in range(N_OUT):
        W[7 + j, j] = coef.get("wq", 0.0)
        W[14 + j, j] = coef.get("wp", 0.0)
        W[21 + j, j] = coef.get("wde", 0.0)
    return {"Wlin": W.astype(np.float32)}


def tree_to_numpy(params) -> dict:
    return {k: {kk: np.asarray(vv, dtype=np.float64) for kk, vv in v.items()}
            for k, v in params.items()}


def tree_from_numpy(p: dict):
    return {k: {kk: jnp.asarray(vv, dtype=jnp.float32) for kk, vv in v.items()}
            for k, v in p.items()}
