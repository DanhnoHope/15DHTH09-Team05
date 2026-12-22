"""Điều phối thí nghiệm sim2sim: cấu hình, các lần chạy chuẩn, lưu/đọc dữ liệu."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import metrics, model, rollout

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | str | None = None) -> dict:
    path = Path(path) if path else ROOT / "config" / "experiment.json"
    return json.loads(Path(path).read_text(encoding="utf-8"))


def perturbed_params_from_cfg(cfg: dict) -> dict:
    return model.perturbed_params(**cfg["perturbation"])


def make_initial_state(seed: int, m_dummy_xml: str) -> tuple[np.ndarray, np.ndarray]:
    """Trạng thái đầu có nhiễu nhỏ, GIỐNG NHAU cho cả hai engine (cùng seed)."""
    import mujoco

    m = mujoco.MjModel.from_xml_string(m_dummy_xml)
    rng = np.random.default_rng(1000 + seed)
    q = rollout.initial_qpos(m)
    qvel = np.zeros(m.nv)
    # nhiễu vị trí gốc ±1 cm, nhiễu khớp ±0.01 rad, vận tốc đầu ±0.02
    q[0] += rng.uniform(-0.01, 0.01)
    q[1] += rng.uniform(-0.01, 0.01)
    q[2] += rng.uniform(-0.005, 0.005)
    for adr in [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]:
        q[adr] += rng.uniform(-0.01, 0.01)
    qvel[:] = rng.uniform(-0.02, 0.02, size=m.nv)
    return q, qvel


def run_source(cfg: dict, seed: int, xml: str | None = None) -> dict:
    """Engine S ("thực tế giả lập"): MuJoCo C + tham số vật lý GỐC."""
    xml = xml or model.build_mjcf(model.TRUE_PARAMS)
    q0, v0 = make_initial_state(seed, xml)
    return rollout.rollout_mujoco_c(xml, cfg["duration"], qpos0=q0, qvel0=v0)


def run_target_baseline(cfg: dict, seed: int) -> dict:
    """Engine T, KHÔNG residual: MJX + tham số vật lý bị lệch."""
    xml = model.build_mjcf(perturbed_params_from_cfg(cfg))
    q0, v0 = make_initial_state(seed, xml)
    return rollout.rollout_mjx(xml, cfg["duration"], qpos0=q0, qvel0=v0)


def run_target_residual(cfg: dict, seed: int, res_params) -> dict:
    """Engine T, CÓ residual: MJX + tham số lệch + delta action model."""
    xml = model.build_mjcf(perturbed_params_from_cfg(cfg))
    q0, v0 = make_initial_state(seed, xml)
    return rollout.rollout_mjx(xml, cfg["duration"], qpos0=q0, qvel0=v0,
                               res_params=res_params)


def run_params_only(cfg: dict, seed: int) -> dict:
    """Kiểm tra phân rã sai số: MuJoCo C + tham số LỆCH (chỉ lỗi do tham số)."""
    xml = model.build_mjcf(perturbed_params_from_cfg(cfg))
    q0, v0 = make_initial_state(seed, xml)
    return rollout.rollout_mujoco_c(xml, cfg["duration"], qpos0=q0, qvel0=v0)


def add_time(traj: dict, cfg: dict) -> dict:
    n = len(traj["body_pos"])
    traj["time"] = np.arange(n) * cfg["dt"]
    return traj


# ------------------------------------------------------------------ IO

def save_traj(path: Path | str, traj: dict) -> None:
    """Lưu quỹ đạo dạng npz (nhỏ, đọc lại bằng numpy)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in traj.items()})


def load_traj(path: Path | str) -> dict:
    with np.load(Path(path)) as z:
        return {k: z[k] for k in z.files}


def save_json(path: Path | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_pair(exp: dict, tgt: dict, cfg: dict) -> dict:
    return metrics.compute_errors(exp, tgt, cfg["dt"])
