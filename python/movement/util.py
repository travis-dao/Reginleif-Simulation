import math
import numpy as np

from .leg_config import Vec3, Offset

def rotation_matrix_yaw(yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)

    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])

def leg_to_body_frame(leg_idx: int, foot_pos_lf: Vec3) -> Vec3:
    return Offset.leg_base_pos_bf[leg_idx] + foot_pos_lf

def body_to_leg_frame(leg_idx: int, foot_pos_bf: Vec3) -> Vec3:
    return foot_pos_bf - Offset.leg_base_pos_bf[leg_idx]