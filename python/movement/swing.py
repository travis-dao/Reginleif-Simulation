"""Swing-foot trajectories (world frame) + stance-anchor bookkeeping.

A swing is planned ONCE at liftoff:
    start   = measured foot position at liftoff
    target  = Raibert foot placement  (hip + v_cmd*T_stance/2 + k*(v - v_cmd)), clamped to max_step
    z_end   = mean z of the other stance feet (flat ground)
and then sampled by swing progress s in [0, 1] (from ContactScheduler.swing_progress()):
    xy : minimum-jerk blend start -> target          (zero vel/acc at both ends)
    z  : same blend start_z -> ground_z  +  h * 64 (s(1-s))^3   (zero vel/acc at both ends)

Stance legs are never touched here. Each foot's world "anchor" is latched at touchdown; the anchors
are only used as a diagnostic (anchor_drift): it should stay ~0 for every stance foot while another
leg swings.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class SwingConfig:
    step_height_m: float = 0.05      # peak foot clearance above the straight start->end line
    max_step_m: float = 0.15         # max horizontal distance of the target from the nominal hip foot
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
        self.anchor = np.full((4, 3), np.nan)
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
        self.anchor[i] = np.nan
        self.active[i] = True

    def end(self, i: int, p_touch: np.ndarray) -> None:
        """Touchdown: the foot becomes a stance anchor at its measured position."""
        self.active[i] = False
        self.anchor[i] = p_touch

    def latch_missing(self, foot_w: np.ndarray, stance: np.ndarray) -> None:
        """Anchors of stance feet that never had one (start of the run)."""
        for i in range(4):
            if stance[i] and not np.all(np.isfinite(self.anchor[i])):
                self.anchor[i] = foot_w[i]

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

    # ------------------------------------------------------------ diagnostic
    def anchor_drift(self, foot_w: np.ndarray, stance: np.ndarray) -> float:
        """Max distance [m] a stance foot has moved from its latched anchor."""
        d = [np.linalg.norm(foot_w[i] - self.anchor[i]) for i in range(4)
             if stance[i] and np.all(np.isfinite(self.anchor[i]))]
        return float(max(d)) if d else 0.0


if __name__ == "__main__":
    pl = SwingPlanner()
    pl.begin(1, np.array([0.1, -0.1, 0.0]), np.array([0.12, -0.1]), np.zeros(2), 0.0, 0.2, 0.6)
    p0, v0 = pl.sample(1, 0.0)
    pm, _ = pl.sample(1, 0.5)
    p1, v1 = pl.sample(1, 1.0)
    print("start", p0, "|v|", np.linalg.norm(v0))
    print("mid  ", pm, "(peak z should be", pl.cfg.step_height_m, ")")
    print("end  ", p1, "|v|", np.linalg.norm(v1), "target", pl.target[1])
    # finite-difference check of the analytic velocity
    ds = 1e-6
    for s in (0.2, 0.5, 0.8):
        fd = (pl.sample(1, s + ds)[0] - pl.sample(1, s - ds)[0]) / (2 * ds) / pl.T_sw[1]
        print(f"s={s}: |v - fd| = {np.linalg.norm(pl.sample(1, s)[1] - fd):.2e}")