"""Hai engine mô phỏng dùng cho thí nghiệm sim2sim.

Engine S ("thực tế giả lập"): MuJoCo C (mujoco.mj_step) -- bộ giải C của MuJoCo,
  được coi là môi trường tham chiếu/ground-truth của thí nghiệm.
Engine T ("mô phỏng cần hiệu chỉnh"): MJX (mujoco.mjx) -- hiện thực bằng JAX của
  cùng mô hình vật lý, chạy trên CPU. Đây là một *hiện thực bộ giải khác* (khác
  integrator/solver/thư viện số) nên động lực học không khớp tuyệt đối với engine S.
  Cặp "MJX vs MuJoCo C" là cặp sim2sim đã được chính tài liệu đề tài giai đoạn 1
  (HR-02) nêu như một ví dụ hợp lệ của "hai cài đặt khác nhau của cùng bộ giải".

Ngoài khác biệt engine, biến thể T còn được gán bộ tham số vật lý bị lệch
(xem model.perturbed_params), mô phỏng sai lệch mô hình hoá thường gặp.
"""

from __future__ import annotations

import numpy as np

import mujoco


class _BaseEngine:
    """Giao diện chung: reset / step / state / body_positions."""

    name = "base"

    def __init__(self, xml: str):
        self.xml = xml
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.nq = self.model.nq
        self.nv = self.model.nv
        self.nu = self.model.nu
        self.dt = float(self.model.opt.timestep)
        self.qpos_adr = np.array([self.model.jnt_qposadr[self.model.actuator_trnid[i, 0]]
                                  for i in range(self.nu)])
        self.dof_adr = np.array([self.model.jnt_dofadr[self.model.actuator_trnid[i, 0]]
                                 for i in range(self.nu)])
        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
                         for b in ["pelvis", "torso", "head", "thigh_l", "shin_l",
                                   "foot_l", "thigh_r", "shin_r", "foot_r"]]
        self.pelvis_id = self.body_ids[0]
        self.initial_qpos = self._nominal_qpos()

    def _nominal_qpos(self) -> np.ndarray:
        q = np.zeros(self.nq)
        q[2] = 0.78
        q[3] = 1.0  # quaternion w
        return q

    # --- API ---
    def reset(self) -> dict:
        raise NotImplementedError

    def step(self, ctrl: np.ndarray) -> dict:
        raise NotImplementedError

    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def body_positions(self) -> np.ndarray:
        raise NotImplementedError

    def is_fallen(self, z_threshold: float = 0.55) -> bool:
        return bool(self.body_positions()[0, 2] < z_threshold)


class MujocoEngine(_BaseEngine):
    """Engine S: MuJoCo C, tuần tự, chính xác từng bước."""

    name = "mujoco_c"

    def __init__(self, xml: str):
        super().__init__(xml)
        self.data = mujoco.MjData(self.model)

    def reset(self) -> dict:
        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.observation()

    def step(self, ctrl: np.ndarray) -> dict:
        self.data.ctrl[:] = ctrl
        mujoco.mj_step(self.model, self.data)
        return self.observation()

    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.data.qpos[self.qpos_adr].copy(),
                self.data.qvel[self.dof_adr].copy())

    def body_positions(self) -> np.ndarray:
        return self.data.xpos[self.body_ids].copy()

    def observation(self) -> dict:
        q, qd = self.joint_state()
        return {"time": float(self.data.time), "q": q, "qd": qd,
                "body_pos": self.body_positions()}


class MJXEngine(_BaseEngine):
    """Engine T: MJX (JAX) -- hiện thực khác của cùng mô hình."""

    name = "mjx_jax"

    def __init__(self, xml: str, jit: bool = True):
        super().__init__(xml)
        import jax
        from mujoco import mjx

        self._jax = jax
        self._mjx = mjx
        self.mx_model = mjx.put_model(self.model)
        self._step = jax.jit(mjx.step) if jit else mjx.step
        self.dx = None

    def reset(self) -> dict:
        dx = self._mjx.make_data(self.mx_model)
        dx = dx.replace(qpos=self._jax.numpy.asarray(self.initial_qpos),
                        qvel=self._jax.numpy.zeros(self.nv),
                        ctrl=self._jax.numpy.zeros(self.nu),
                        time=self._jax.numpy.float32(0.0))
        self.dx = self._step(self.mx_model, dx)
        return self.observation()

    def step(self, ctrl: np.ndarray) -> dict:
        dx = self.dx.replace(ctrl=self._jax.numpy.asarray(ctrl, dtype=self._jax.numpy.float32))
        self.dx = self._step(self.mx_model, dx)
        return self.observation()

    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(self.dx.qpos)[self.qpos_adr]
        qd = np.asarray(self.dx.qvel)[self.dof_adr]
        return q.astype(np.float64), qd.astype(np.float64)

    def body_positions(self) -> np.ndarray:
        # xpos được cập nhật bởi mjx.step; an toàn khi gọi kinematics lại.
        dx = self._mjx.kinematics(self.mx_model, self.dx)
        self.dx = dx
        return np.asarray(dx.xpos)[self.body_ids].astype(np.float64)

    def observation(self) -> dict:
        q, qd = self.joint_state()
        return {"time": float(np.asarray(self.dx.time)), "q": q, "qd": qd,
                "body_pos": self.body_positions()}
