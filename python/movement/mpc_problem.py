from typing import List, Optional, Tuple
import numpy as np

from .mpc import State, NX, IDX_THETA, IDX_POS, IDX_VEL, IDX_G, NUM_LEGS
from .command import BodyCommand

def landing_steps(contact: List[List[bool]]) -> List[Optional[int]]:
    """Per leg: the first horizon step at which the leg is in stance again after having been in
    the air (None if it does not land inside the horizon). Includes the push, when the foot is
    still down but already previewed as lifting off."""
    landing: List[Optional[int]] = [None] * NUM_LEGS
    left = [False] * NUM_LEGS
    for k, row in enumerate(contact):
        for i in range(NUM_LEGS):
            if not row[i]:
                left[i] = True
            elif left[i] and landing[i] is None:
                landing[i] = k
    return landing

def reference(n: int, dt: float, s0: State, body: BodyCommand, yaw_des: float, com_at) -> List[np.ndarray]:
    out = []
    for k in range(n):
        x = np.zeros(NX)
        x[IDX_THETA:IDX_THETA + 3] = [body.roll_ref, body.pitch_ref, yaw_des]
        p, v = com_at((k + 1) * dt)
        x[IDX_POS:IDX_POS + 3] = [p[0], p[1], body.z_ref]
        x[IDX_VEL:IDX_VEL + 2] = v
        x[IDX_G] = s0.g
        out.append(x)
    return out

def foot_rel_pos(n: int, s0_pos: np.ndarray, foot_w: np.ndarray, x_ref: List[np.ndarray], contact: List[List[bool]], landing: List[Optional[int]], planned: List[bool], targets: List[np.ndarray]) -> List[np.ndarray]:
    """Stance feet: measured world position (true lever arms). A planned foot that is (or will
    be) in the air at some earlier horizon step and is in stance again at step k lands at its
    planned swing target. This also covers the push phase, when the foot is still down."""
    out = []
    for k in range(n):
        com = s0_pos if k == 0 else x_ref[k - 1][IDX_POS:IDX_POS + 3]
        rel = foot_w - com
        for i in range(NUM_LEGS):
            if contact[k][i] and planned[i] and landing[i] is not None and k >= landing[i]:
                rel[i] = targets[i] - com
        out.append(rel)
    return out