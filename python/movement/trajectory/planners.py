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

from ..util.math import bump, minjerk


# =============================================================================== swing
@dataclass
class SwingConfig:
    step_height_m: float = 0.06      # peak foot clearance above the straight start->end line
    step_length_m: float = 0.08      # nominal stride (landing -> liftoff, body frame); sets the gait period
    max_step_m: float = 0.14         # max horizontal distance of the target from the neutral foot
    k_raibert_s: float = 0.06        # velocity-error foot placement gain [s]


class SwingPlanner:
    XY_DONE = 0.85    # over the landing spot from here on
    APEX = 0.50       # highest point
    HOVER_M = 0.010   # height above the final target when XY finishes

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
    def sample(self, i: int, s: float) -> Tuple[np.ndarray, np.ndarray]:
        """World-frame foot position and velocity at swing progress s."""
        s = float(np.clip(s, 0.0, 1.0))
        start, end = self.start[i], self.target[i]
        p, v = start.copy(), np.zeros(3)

        b, _, db, _ = minjerk(min(s / self.XY_DONE, 1.0))
        d = end[:2] - start[:2]
        p[:2] += d * b
        v[:2] = d * db / self.XY_DONE

        apex = max(start[2], end[2]) + self.cfg.step_height_m
        hover = end[2] + self.HOVER_M
        if s < self.APEX:
            s0, s1, z0, z1 = 0.0, self.APEX, start[2], apex
        elif s < self.XY_DONE:
            s0, s1, z0, z1 = self.APEX, self.XY_DONE, apex, hover
        else:
            s0, s1, z0, z1 = self.XY_DONE, 1.0, hover, end[2]
        b, _, db, _ = minjerk((s - s0) / (s1 - s0))
        p[2] = z0 + (z1 - z0) * b
        v[2] = (z1 - z0) * db / (s1 - s0)
        return p, v / self.T_sw[i]


# =============================================================================== stance
class StancePlanner:
    """CoM reference for the stance legs: a critically damped velocity filter with an
    acceleration clamp, tracking a live world-frame velocity command. Gait sequencing
    (when a push starts or ends) lives in the ContactScheduler / Core, not here."""

    def __init__(self, cfg: SwingConfig = SwingConfig(),
                 omega: float = 12.0,       # tracking bandwidth [rad/s]
                 a_max: float = 2.0,        # CoM acceleration clamp [m/s^2]
                 v_max: float = 0.5):       # command clamp [m/s]
        self.cfg = cfg                      # needs push_gain, max_push_n
        self.omega, self.a_max, self.v_max = omega, a_max, v_max
        self.v_cmd = np.zeros(2)            # target CoM velocity, world xy
        self.com_displacement = np.zeros(2) # CoM displacement from the hold point
        self.vel = np.zeros(2)              # filtered velocity reference
        self.acc = np.zeros(2)              # filtered acceleration reference

    # ------------------------------------------------------------ commands
    def reset(self) -> None:
        """Zero the reference"""
        self.v_cmd = np.zeros(2)
        self.com_displacement = np.zeros(2)
        self.vel = np.zeros(2)
        self.acc = np.zeros(2)

    def set_command(self, vel_xy_w: np.ndarray) -> None:
        self.v_cmd = self._clamp(vel_xy_w)

    def _clamp(self, v) -> np.ndarray:
        v = np.asarray(v, dtype=float).reshape(2).copy()
        n = float(np.linalg.norm(v))
        return v * (self.v_max / n) if n > self.v_max else v

    # ------------------------------------------------------------ dynamics
    def _step(self, p, v, a, v_c, dt):
        """One filter step"""
        w = self.omega

        # discrete-time approximation -> (vel error correction + accel damp) * dt
        a = a + ( w * w * (v_c - v) + -2.0 * w * a) * dt

        n = float(np.linalg.norm(a))    # magnitude
        if n > self.a_max:              # limit accel
            a = a * (self.a_max / n)
        
        v = v + a * dt      # v + a * dt
        p = p + v * dt      # p + v * dt
        return p, v, a

    def update(self, dt_s: float) -> np.ndarray:
        """Advance the reference one control tick; returns the current shift"""
        self.com_displacement, self.vel, self.acc = self._step(self.com_displacement, self.vel, self.acc, self.v_cmd, dt_s)
        return self.com_displacement

    # ------------------------------------------------------------ sampling
    def reference(self):
        """CoM reference (pos, vel, acc), world xy."""
        return self.com_displacement, self.vel, self.acc

    def predict(self, t_ahead: float, v_cmd: Optional[np.ndarray] = None, h: float = 0.01):
        """(pos, vel) t_ahead seconds from now, assuming the command stays at v_cmd
        (default: the current one). Does not modify state."""
        v_c = self.v_cmd if v_cmd is None else self._clamp(v_cmd)
        p, v, a = self.com_displacement.copy(), self.vel.copy(), self.acc.copy()
        n = int(np.ceil(max(t_ahead, 0.0) / h))
        if n > 0:
            dt = t_ahead / n
            for _ in range(n):
                p, v, a = self._step(p, v, a, v_c, dt)
        return p, v

    @property
    def settled(self) -> bool:
        return bool(np.linalg.norm(self.vel) < 1e-3 and np.linalg.norm(self.v_cmd) < 1e-3)

    # ------------------------------------------------------------ forces
    def push_forces(self, stance: np.ndarray, mass_kg: float) -> np.ndarray:
        """(4,3) world-frame feed-forward ground force ON each stance foot that accelerates the
        body along the reference (m*a split over the stance feet). Zero for swing legs."""
        f = np.zeros((4, 3))
        n = int(np.sum(stance))
        if n == 0:
            return f
        fxy = self.cfg.push_gain * mass_kg * self.acc / n
        m = float(np.linalg.norm(fxy))
        if m > self.cfg.max_push_n:
            fxy *= self.cfg.max_push_n / m
        for i in range(4):
            if stance[i]:
                f[i, :2] = fxy
        return f