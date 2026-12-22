"""Biped rút gọn "biped6" (6 khớp được truyền động) cho thí nghiệm sim2sim HR-15.

Mô hình được SINH RA từ một bộ tham số vật lý (params) để có thể:
  - tạo biến thể "thực tế giả lập" (params gốc, TRUE_PARAMS)
  - tạo biến thể "mô phỏng" bị lệch (params bị nhiễu, xem perturbed_params())
  - quét tham số vật lý (mass/friction/damping/armature scale)

Mô hình này KHÔNG phải robot Unitree G1 của ASAP. Đây là một biped 6 DoF do nhóm
tự dựng để kiểm chứng ý tưởng residual action model trong điều kiện phần cứng hạn chế.
"""

from __future__ import annotations

import copy
import json

# Các khớp được truyền động, thứ tự này được dùng xuyên suốt code.
ACTUATED_JOINTS = [
    "torso_yaw",
    "hip_pitch_l",
    "knee_pitch_l",
    "ankle_pitch_l",
    "hip_pitch_r",
    "knee_pitch_r",
    "ankle_pitch_r",
]

# Các body dùng để tính sai số vị trí (MPJPE). Bỏ "pelvis" khi tính root-relative.
TRACKED_BODIES = ["pelvis", "torso", "head", "thigh_l", "shin_l", "foot_l",
                  "thigh_r", "shin_r", "foot_r"]

TRUE_PARAMS = {
    "mass_scale": 1.0,
    "friction_scale": 1.0,
    "damping_scale": 1.0,
    "armature_scale": 1.0,
    "gravity": -9.81,
    "timestep": 0.002,
}


def perturbed_params(mass_scale=1.12, friction_scale=0.55,
                     damping_scale=1.8, armature_scale=2.0):
    """Sai lệch mô hình hoá điển hình: khối lượng, ma sát, cản, quán tính rotor."""
    p = copy.deepcopy(TRUE_PARAMS)
    p.update(mass_scale=mass_scale, friction_scale=friction_scale,
             damping_scale=damping_scale, armature_scale=armature_scale)
    return p


def build_mjcf(params: dict, model_name: str = "hr15_biped6") -> str:
    """Sinh chuỗi MJCF từ bộ tham số vật lý."""
    ms = float(params["mass_scale"])
    fs = float(params["friction_scale"])
    ds = float(params["damping_scale"])
    ar = float(params["armature_scale"])
    g = float(params["gravity"])
    ts = float(params["timestep"])

    base_fric = 0.9 * fs
    ground_fric = 1.0 * fs
    jdamp = 0.6 * ds
    arm = 0.01 * ar

    def leg(side: str) -> str:
        s = side
        return f"""
      <body name="thigh_{s}" pos="0 {'-' if s == 'r' else ''}0.11 -0.07">
        <joint name="hip_pitch_{s}" type="hinge" axis="0 1 0" range="-1.6 1.0"/>
        <geom name="thigh_geom_{s}" type="box" size="0.045 0.045 0.17" pos="0 0 -0.17" mass="{3.5 * ms:.5f}"/>
        <body name="shin_{s}" pos="0 0 -0.34">
          <joint name="knee_pitch_{s}" type="hinge" axis="0 1 0" range="-0.1 2.3"/>
          <geom name="shin_geom_{s}" type="box" size="0.040 0.040 0.16" pos="0 0 -0.16" mass="{2.5 * ms:.5f}"/>
          <body name="foot_{s}" pos="0 0 -0.32">
            <joint name="ankle_pitch_{s}" type="hinge" axis="0 1 0" range="-0.9 0.9"/>
            <geom name="foot_geom_{s}" type="box" size="0.10 0.05 0.025" pos="0.05 0 -0.025" mass="{1.5 * ms:.5f}"/>
          </body>
        </body>
      </body>"""

    xml = f"""<mujoco model="{model_name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{ts}" gravity="0 0 {g}" integrator="Euler" cone="pyramidal" iterations="20"/>
  <default>
    <joint armature="{arm}" damping="{jdamp}" frictionloss="0.05"/>
    <geom friction="{base_fric:.4f} 0.02 0.001" condim="3" rgba="0.55 0.62 0.78 1"/>
    <motor ctrlrange="-300 300" ctrllimited="true"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="{ground_fric:.4f} 0.02 0.001" rgba="0.8 0.8 0.8 1"/>
    <body name="pelvis" pos="0 0 0.78">
      <freejoint name="root"/>
      <geom name="pelvis_geom" type="box" size="0.11 0.09 0.07" mass="{6.0 * ms:.5f}"/>
      <body name="torso" pos="0 0 0.10">
        <joint name="torso_yaw" type="hinge" axis="0 0 1" range="-0.7 0.7"/>
        <geom name="torso_geom" type="box" size="0.10 0.07 0.13" pos="0 0 0.13" mass="{4.0 * ms:.5f}"/>
        <body name="head" pos="0 0 0.28">
          <geom name="head_geom" type="sphere" size="0.055" mass="{1.0 * ms:.5f}"/>
        </body>
      </body>{leg('l')}{leg('r')}
    </body>
  </worldbody>
  <actuator>
    <motor name="m_torso_yaw" joint="torso_yaw"/>
    <motor name="m_hip_pitch_l" joint="hip_pitch_l"/>
    <motor name="m_knee_pitch_l" joint="knee_pitch_l"/>
    <motor name="m_ankle_pitch_l" joint="ankle_pitch_l"/>
    <motor name="m_hip_pitch_r" joint="hip_pitch_r"/>
    <motor name="m_knee_pitch_r" joint="knee_pitch_r"/>
    <motor name="m_ankle_pitch_r" joint="ankle_pitch_r"/>
  </actuator>
</mujoco>
"""
    return xml


def params_fingerprint(params: dict) -> str:
    return json.dumps({k: round(float(v), 6) for k, v in sorted(params.items())},
                      sort_keys=True)
