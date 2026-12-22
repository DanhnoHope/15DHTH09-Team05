"""Chuyển động tham chiếu (reference motion) cho bài toán squat-stand.

Reference là một quỹ đạo khớp NOMINAL do nhóm tự định nghĩa (một chu kỳ squat
xuống - đứng lên, profill raised-cosine), KHÔNG phải dữ liệu mocap G1 của ASAP.
Vị trí body tham chiếu được tính bằng forward kinematics trên mô hình "thực tế
giả lập" ở đúng tư thế khớp danh nghĩa, nên hoàn toàn xác định và tái lập được.
"""

from __future__ import annotations

import numpy as np

# Biên độ khớp cho squat (radian). Quy ước dấu:
#   hip_pitch âm  -> đùi đưa về trước
#   knee_pitch dương -> gập gối
#   ankle_pitch = -(hip + knee) -> bàn chân phẳng
HIP = -0.55
KNEE = 1.10
ANKLE = -(HIP + KNEE)

JOINT_ORDER = ["torso_yaw", "hip_pitch_l", "knee_pitch_l", "ankle_pitch_l",
               "hip_pitch_r", "knee_pitch_r", "ankle_pitch_r"]

AMPLITUDE = np.array([0.0, HIP, KNEE, ANKLE, HIP, KNEE, ANKLE], dtype=np.float64)


def phase(t: float, duration: float) -> float:
    """Một chu kỳ xuống-lên: 0 -> 1 -> 0 (raised cosine)."""
    u = np.clip(t / duration, 0.0, 1.0)
    return float(0.5 * (1.0 - np.cos(2.0 * np.pi * u)))


def q_ref(t: float, duration: float) -> np.ndarray:
    return AMPLITUDE * phase(t, duration)


def qd_ref(t: float, duration: float) -> np.ndarray:
    u = np.clip(t / duration, 0.0, 1.0)
    dphase = np.pi / duration * np.sin(2.0 * np.pi * u)
    if t >= duration:
        return np.zeros_like(AMPLITUDE)
    return AMPLITUDE * dphase


def reference_trajectory(duration: float, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả về (times, q_ref[n,7], qd_ref[n,7]) trên lưới dt."""
    n = int(round(duration / dt)) + 1
    times = np.arange(n) * dt
    q = np.stack([q_ref(t, duration) for t in times])
    qd = np.stack([qd_ref(t, duration) for t in times])
    return times, q, qd
