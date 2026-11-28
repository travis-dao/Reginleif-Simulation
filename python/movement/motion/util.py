import math
import numpy as np
from typing import List

from movement.leg.leg_config import Vec3, Offset

def foot_forces_to_positions(
    foot_forces: List[Vec3],
    gain_mm_per_n: float = 0.5,
    max_correction_mm: float = 30.0,
) -> List[Vec3]:
    """
    Map world-frame ground reaction forces to heuristic foot corrections.

    Args:
        foot_forces: Ground reaction forces in Newtons, world frame.
        gain_mm_per_n: Correction gain in mm/N.
        max_correction_mm: Maximum correction magnitude per foot, in mm.

    Returns:
        World-frame displacement vectors in millimeters.
    """
    corrections: List[Vec3] = []

    for force in foot_forces:
        # Position-controlled leg = stiff spring: to PUSH on the body with force f
        # the foot target must go the opposite way (deeper into the ground / back
        # for forward thrust). Hence the minus sign.
        dx = -force.x * gain_mm_per_n
        dy = -force.y * gain_mm_per_n
        dz = -force.z * gain_mm_per_n

        magnitude = (dx * dx + dy * dy + dz * dz) ** 0.5

        if magnitude > max_correction_mm:
            scale = max_correction_mm / magnitude
            dx *= scale
            dy *= scale
            dz *= scale

        corrections.append(Vec3(dx, dy, dz))

    return corrections

def rotation_matrix_yaw(yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)

    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])

def legToBodyFrame(leg_idx: int, foot_pos_lf: Vec3) -> Vec3:
    return Offset.leg_base_pos_bf[leg_idx] + foot_pos_lf

def bodyToLegFrame(leg_idx: int, foot_pos_bf: Vec3) -> Vec3:
    return foot_pos_bf - Offset.leg_base_pos_bf[leg_idx]

def legToWorldFrame(leg_idx: int, foot_pos_lf: Vec3, body_pos_wf: Vec3, yaw: float) -> Vec3:
    foot_pos_bf = legToBodyFrame(leg_idx, foot_pos_lf)
    R_wb = rotation_matrix_yaw(yaw)

    p_b = np.array([foot_pos_bf.x, foot_pos_bf.y, foot_pos_bf.z])
    p_w = np.array([body_pos_wf.x, body_pos_wf.y, body_pos_wf.z]) + R_wb @ p_b

    return Vec3(float(p_w[0]), float(p_w[1]), float(p_w[2]))

def world_vector_to_leg_frame(vector_wf: Vec3, yaw: float) -> Vec3:
    """Rotate a vector from world axes into body-aligned leg axes.

    This transforms a displacement vector, so no translations are applied.
    Assumes leg axes are aligned with the body axes and ignores roll/pitch.
    """
    R_wb = rotation_matrix_yaw(yaw)

    v_w = np.array([vector_wf.x, vector_wf.y, vector_wf.z])
    v_b = R_wb.T @ v_w

    return Vec3(float(v_b[0]), float(v_b[1]), float(v_b[2]))