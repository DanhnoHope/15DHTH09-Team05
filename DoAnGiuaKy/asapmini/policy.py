"""Bộ điều khiển bám quỹ đạo tham chiếu (baseline) + hook cho residual action."""

from __future__ import annotations

import numpy as np

from . import reference

# Gain PD cho từng khớp (thứ tự theo reference.JOINT_ORDER)
KP = np.array([40.0, 130.0, 150.0, 70.0, 130.0, 150.0, 70.0])
KD = np.array([4.0, 9.0, 10.0, 5.0, 9.0, 10.0, 5.0])
CTRL_LIMIT = 300.0


class PDController:
    """Policy bám quỹ đạo khớp: tau = kp*(q_ref-q) + kd*(qd_ref-qd).

    Đây KHÔNG phải policy RL của ASAP. Đây là controller bám quỹ đạo dùng chung cho
    cả hai engine để phép so sánh baseline/residual là công bằng: cùng policy, cùng
    reference, cùng gain, chỉ khác môi trường chạy.
    """

    def __init__(self, duration: float, kp=None, kd=None, limit: float = CTRL_LIMIT):
        self.duration = float(duration)
        self.kp = KP.copy() if kp is None else np.asarray(kp, dtype=np.float64)
        self.kd = KD.copy() if kd is None else np.asarray(kd, dtype=np.float64)
        self.limit = float(limit)

    def nominal(self, t: float) -> np.ndarray:
        return self.kp * (reference.q_ref(t, self.duration) - reference.q_ref(0, self.duration) * 0) \
            + self.kd * reference.qd_ref(t, self.duration)

    def __call__(self, t: float, q: np.ndarray, qd: np.ndarray,
                 delta: np.ndarray | None = None) -> np.ndarray:
        qr = reference.q_ref(t, self.duration)
        qdr = reference.qd_ref(t, self.duration)
        tau = self.kp * (qr - q) + self.kd * (qdr - qd)
        if delta is not None:
            tau = tau + np.asarray(delta, dtype=np.float64)
        return np.clip(tau, -self.limit, self.limit)
