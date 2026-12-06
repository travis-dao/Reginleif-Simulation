"""Swing-foot trajectories (world frame).

A swing is planned ONCE at liftoff:
    start   = measured foot position at liftoff
    target  = Raibert foot placement  (hip + v_cmd*T_stance/2 + k*(v - v_cmd)), clamped to max_step
              The gait period is chosen so that T_stance = step_length / |v_cmd|, so the nominal
              target is neutral + step_length/2 along the command and the stance foot sweeps from
              there to neutral - step_length/2 in the body frame. The k term then trims the step.
    z_end   = mean z of the other stance feet (flat ground)
and then sampled by swing progress s in [0, 1] (from ContactScheduler.swing_progress()):
    xy : minimum-jerk blend start -> target          (zero vel/acc at both ends)
    z  : same blend start_z -> ground_z  +  h * 64 (s(1-s))^3   (zero vel/acc at both ends)

Stance legs are never touched here.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class SwingConfig:
    step_height_m: float = 0.06      # peak foot clearance above the straight start->end line
    step_length_m: float = 0.10      # nominal stride (landing -> liftoff, body frame); sets the gait period
    max_step_m: float = 0.12         # max horizontal distance of the target from the neutral foot
    k_raibert_s: float = 0.03        # velocity-error foot placement gain [s]


def _blend(s: float) -> Tuple[float, float]:
    """min-jerk 0->1 and its ds-derivative."""
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s * s), 30.0 * (s * (1.0 - s)) ** 2


def _bump(s: float) -> Tuple[float, float]:
    """0->1->0 lift profile with zero vel/acc at both ends, and its ds-derivative."""
    u = s * (1.0 - s)
    return 64.0 * u ** 3, 192.0 * u ** 2 * (1.0 - 2.0 * s)


class SwingPlanner:
    def __init__(self, cfg: Optional[SwingConfig] = None):
        self.cfg = cfg or SwingConfig()
        self.active = np.zeros(4, dtype=bool)
        self.start = np.zeros((4, 3))
        self.target = np.zeros((4, 3))
        self.T_sw = np.full(4, 0.2)
        self.vel_cmd = np.zeros(2)       # desired CoM velocity (world xy) used for foot placement

    # ------------------------------------------------------------ events
    def begin(self, i: int, p_start: np.ndarray, hip_xy: np.ndarray, v_xy: np.ndarray,
              z_ground: float, T_swing: float, T_stance: float) -> None:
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
        """Touchdown: the swing is over."""
        self.active[i] = False

    # ------------------------------------------------------------ sampling
    def sample(self, i: int, s: float) -> Tuple[np.ndarray, np.ndarray]:
        """World-frame foot position and velocity at swing progress s."""
        s = float(np.clip(s, 0.0, 1.0))
        b, db = _blend(s)
        h, dh = _bump(s)
        d = self.target[i] - self.start[i]
        p = self.start[i] + d * b
        v = d * db
        p[2] += self.cfg.step_height_m * h
        v[2] += self.cfg.step_height_m * dh
        return p, v / self.T_sw[i]