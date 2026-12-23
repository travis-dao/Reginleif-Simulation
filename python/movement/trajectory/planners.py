from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..util.math import bump, minjerk
from ..config import *


# =============================================================================== swing
@dataclass
class SwingConfig:
    step_height_m: float = STEP_HEIGHT_M      # peak foot clearance above the straight start->end line
    step_length_m: float = STEP_LENGTH_M      # nominal stride (landing -> liftoff, body frame); sets the gait period
    max_step_m: float = MAX_STEP_LENGTH_M     # max horizontal distance of the target from the neutral foot
    k_raibert_s: float = 0.0                 # velocity-error foot placement gain [s]


class SwingPlanner:
    XY_DONE = 0.85    # over the landing spot from here on
    APEX = 0.50       # highest point

    def __init__(self, cfg: SwingConfig = SwingConfig()):
        self.cfg = cfg
        self.active = np.zeros(4, dtype=bool)
        self.start = np.zeros((4, 3))
        self.target = np.zeros((4, 3))
        self.T_sw = np.full(4, 0.2)
        self.vel_cmd = np.zeros(2)       # desired CoM velocity (world xy) used for foot placement

    # ------------------------------------------------------------ events
    def begin(self, i: int, p_start: np.ndarray, hip_xy: np.ndarray, v_xy: np.ndarray, z_ground: float, T_swing: float, T_stance: float) -> None:
        c = self.cfg
        off = self.vel_cmd * (0.5 * T_stance) + c.k_raibert_s * (np.asarray(v_xy) - self.vel_cmd)
        n = float(np.linalg.norm(off))
        if n > c.max_step_m:
            off *= c.max_step_m / n
        self.start[i] = p_start
        self.target[i, :2] = np.asarray(hip_xy) + off
        self.target[i, 2] = z_ground
        self.T_sw[i] = max(T_swing, 1e-3)
        self.active[i] = True

    def end(self, i: int) -> None:
        self.active[i] = False

    def announce(self, i: int) -> None:
        self.active[i] = False

    # ------------------------------------------------------------ sampling
    def sample(self, i, s):
        s = float(np.clip(s, 0.0, 1.0))
        start, end = self.start[i], self.target[i]
        p, v = start.copy(), np.zeros(3)

        b, _, db, _ = minjerk(min(s / self.XY_DONE, 1.0))
        d = end[:2] - start[:2]
        p[:2] += d * b
        v[:2] = d * db / self.XY_DONE

        apex = max(start[2], end[2]) + self.cfg.step_height_m
        if s < self.APEX:
            s0, s1, z0, z1 = 0.0, self.APEX, start[2], apex
        else:
            s0, s1, z0, z1 = self.APEX, 1.0, apex, end[2]
        b, _, db, _ = minjerk((s - s0) / (s1 - s0))
        p[2] = z0 + (z1 - z0) * b
        v[2] = (z1 - z0) * db / (s1 - s0)
        return p, v / self.T_sw[i]