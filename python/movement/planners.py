"""Swing-foot and stance-leg planners (world frame).

SwingPlanner
------------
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
Stance legs are never touched by it.

StancePlanner
-------------
While a leg steps, the stance feet stay planted and the body is driven forward over them at a
COMMANDED VELOCITY, so in the body frame every stance foot sweeps backward: the stance legs push
the ground back and the ground pushes the body forward. The same velocity command is what a full
walk uses (MPC reference velocity + Raibert foot placement), so a single step is just a walk that
runs for one swing.

begin(vel_xy_w, T_up, T_hold, T_down) plans the velocity profile ONCE (w = 0..1 scales vel_xy_w):
    up   (T_up,   the lead)  : w = min-jerk 0 -> 1
    hold (T_hold, the swing) : w = 1
    down (T_down, the tail)  : w = min-jerk 1 -> 0
and it is sampled by time t (closed-form integrals, so the MPC horizon can look ahead):
    pos : shift0 + v_cmd * int w dt        vel : v_cmd * w        acc : v_cmd * dw/dt
Net displacement of a push = v_cmd * (T_up/2 + T_hold + T_down/2).

Outputs used by the rest of the stack:
    shift / profile(t)  -> MPC CoM reference (pos, vel) and the stance nominal shift (LegController)
    push_forces(...)    -> feed-forward ground force m*a/n_stance on each stance foot, which carries
                           the push before the MPC force ramp has taken over (LegController blends it
                           out with the ramp; the MPC reference already contains the same motion).
Swing legs are never touched by it.

During a walk each stance foot is planted at its landing target (neutral + step_length/2) and the
body velocity carries it back to neutral - step_length/2 by liftoff; that sweep is a consequence of
the CoM velocity and the gait period (T_stance = step_length / v), nothing is commanded here.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .util.math import bump, minjerk


# =============================================================================== swing
@dataclass
class SwingConfig:
    step_height_m: float = 0.06      # peak foot clearance above the straight start->end line
    step_length_m: float = 0.10      # nominal stride (landing -> liftoff, body frame); sets the gait period
    max_step_m: float = 0.12         # max horizontal distance of the target from the neutral foot
    k_raibert_s: float = 0.03        # velocity-error foot placement gain [s]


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
        b, _, db, _ = minjerk(s)
        h, dh = bump(s)
        d = self.target[i] - self.start[i]
        p = self.start[i] + d * b
        v = d * db
        p[2] += self.cfg.step_height_m * h
        v[2] += self.cfg.step_height_m * dh
        return p, v / self.T_sw[i]


# =============================================================================== stance

class StancePlanner:
    def __init__(self):
        self.active = False
        self.t = 0.0
        self.T_up = self.T_hold = self.T_down = 0.1
        self.v_cmd = np.zeros(2)
        self.shift = np.zeros(2)        # current CoM displacement from the base hold position (persists)
        self._shift0 = np.zeros(2)

    # ------------------------------------------------------------ events
    def begin(self, vel_xy_w: np.ndarray, T_up: float, T_hold: float, T_down: float) -> None:
        """Start a push at command velocity vel_xy_w (world xy): ramp up, hold, ramp down."""
        self._shift0 = self.shift.copy()
        self.v_cmd = np.asarray(vel_xy_w, dtype=float).reshape(2).copy()
        self.T_up, self.T_hold, self.T_down = max(T_up, 1e-3), max(T_hold, 0.0), max(T_down, 1e-3)
        self.t = 0.0
        self.active = True

    @property
    def T(self) -> float:
        return self.T_up + self.T_hold + self.T_down

    def update(self, dt_s: float) -> np.ndarray:
        """Advance time; returns the current shift. Call every control tick."""
        if self.active:
            self.t += dt_s
            self.shift = self.profile(self.t)[0]
        return self.shift

    def finish(self) -> None:
        self.shift = self.profile(self.T)[0]
        self._shift0 = self.shift.copy()
        self.v_cmd = np.zeros(2)
        self.active = False

    @property
    def done(self) -> bool:
        return self.active and self.t >= self.T

    # ------------------------------------------------------------ sampling
    def profile(self, t: float):
        """CoM reference (pos, vel), world xy, t seconds into the push."""
        t = float(np.clip(t, 0.0, self.T))
        Tu, Th, Td = self.T_up, self.T_hold, self.T_down
        if t < Tu:
            b, _, I, _ = minjerk(t / Tu)
            p, w = Tu * I, b
        elif t < Tu + Th:
            p, w = 0.5 * Tu + (t - Tu), 1.0
        else:
            tau = t - Tu - Th
            b, _, I, _ = minjerk(tau / Td)
            p, w = 0.5 * Tu + Th + tau - Td * I, 1.0 - b
        return self._shift0 + self.v_cmd * p, self.v_cmd * w

    def push_forces(self, stance: np.ndarray, mass_kg: float) -> np.ndarray:
        """(4,3) world-frame feed-forward ground force ON each stance foot that accelerates the body
        along the push (m*a split over the stance feet). Zero for swing legs and when idle."""
        f = np.zeros((4, 3))
        if not self.active:
            return f
        n = int(np.sum(stance))
        if n == 0:
            return f
        fxy = self.cfg.push_gain * mass_kg * self.profile(self.t)[2] / n
        m = float(np.linalg.norm(fxy))
        if m > self.cfg.max_push_n:
            fxy *= self.cfg.max_push_n / m
        for i in range(4):
            if stance[i]:
                f[i, :2] = fxy
        return f