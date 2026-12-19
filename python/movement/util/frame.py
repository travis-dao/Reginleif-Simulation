import numpy as np

from .leg_config import Vec3, Offset

def rot_from_rpy(rpy: np.ndarray) -> np.ndarray:
    """rpy = (roll, pitch, yaw) [rad], ZYX convention -> body-to-world rotation."""
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx

def leg_to_body_frame(leg_idx: int, foot_pos_lf: Vec3) -> Vec3:
    return Offset.leg_base_pos_bf[leg_idx] + foot_pos_lf

def body_to_leg_frame(leg_idx: int, foot_pos_bf: Vec3) -> Vec3:
    return foot_pos_bf - Offset.leg_base_pos_bf[leg_idx]

def vec3_to_np(v: Vec3, scale: float) -> np.ndarray:
    return np.array([v.x, v.y, v.z]) * scale

def foot_pos_world(s0, foot_body: np.ndarray) -> np.ndarray:
    R = rot_from_rpy(np.array([s0.roll, s0.pitch, s0.yaw]))
    return s0.pos + foot_body @ R.T