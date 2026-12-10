"""Pure builders that turn the current plan into one MPCProblem.

Nothing here keeps state or touches the solver. Solve cadence lives in MPCRunner and swing
planning lives in the planners; this module only assembles arrays from what they produced.
"""
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..command.body_command import BodyCommand
from .mpc import MPCProblem, State, NX, IDX_THETA, IDX_POS, IDX_OMEGA, IDX_VEL, IDX_G, NUM_LEGS

__all__ = ["landing_steps", "reference", "foot_rel_pos", "build_problem"]

# t_ahead [s] -> (CoM xy position, CoM xy velocity) in the world frame
ComAt = Callable[[float], Tuple[np.ndarray, np.ndarray]]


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


def reference(n: int, dt: float, s0: State, body: BodyCommand, yaw_des: float, yaw_rate: float, com_at: ComAt) -> List[np.ndarray]:
    """Desired state for each horizon step.

    Indexing: horizon step 0 is the measured state s0, so out[k] is the desired state at horizon
    step k + 1, i.e. at t = (k + 1) * dt. foot_rel_pos relies on this (it reads out[k - 1] for step k).
    """
    out = []
    for k in range(n):
        t = (k + 1) * dt
        x = np.zeros(NX)
        x[IDX_THETA:IDX_THETA + 3] = [body.roll_ref, body.pitch_ref, yaw_des + yaw_rate * t]
        p, v = com_at((k + 1) * dt)
        x[IDX_POS:IDX_POS + 3] = [p[0], p[1], body.z_ref]
        x[IDX_OMEGA + 2] = yaw_rate          # world-z angular velocity
        x[IDX_VEL:IDX_VEL + 2] = v
        x[IDX_G] = s0.g
        out.append(x)
    return out


def foot_rel_pos(
    n: int,
    s0_pos: np.ndarray,
    foot_w: np.ndarray,
    x_ref: List[np.ndarray],
    contact: List[List[bool]],
    landing: List[Optional[int]],
    planned: Sequence[bool],
    targets: Sequence[np.ndarray],
) -> List[np.ndarray]:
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


def build_problem(
    n: int,
    dt: float,
    s0: State,
    foot_w: np.ndarray,
    body: BodyCommand,
    yaw_des: float,
    yaw_rate: float,
    com_at: ComAt,
    contact: List[List[bool]],
    landing: List[Optional[int]],
    planned: Sequence[bool],
    targets: Sequence[np.ndarray],
) -> MPCProblem:
    """Assemble one MPCProblem. Call this AFTER the swing targets for this solve have been
    announced, since `planned` and `targets` are read here."""
    x_ref = reference(n, dt, s0, body, yaw_des, yaw_rate, com_at)
    feet = foot_rel_pos(n, s0.pos, foot_w, x_ref, contact, landing, planned, targets)
    return MPCProblem(x0=s0, x_ref=x_ref, foot_rel_pos=feet, contact=contact)