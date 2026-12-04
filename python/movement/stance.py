"""Stance-leg push-back during a step (world frame) + CoM velocity profile.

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
Swing legs are never touched here.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class StanceConfig:
    push_gain: float = 1.0          # scale on the feed-forward push force (0 disables it)
    max_push_n: float = 20.0        # per-foot clamp on the horizontal feed-forward force [N]


def _ramp(a: float) -> Tuple[float, float, float, float]:
    """min-jerk 0->1 (b), its integral from 0 (I), and first / second da-derivatives."""
    b = a ** 3 * (10.0 - 15.0 * a + 6.0 * a * a)
    I = a ** 4 * (2.5 - 3.0 * a + a * a)
    db = 30.0 * (a * (1.0 - a)) ** 2
    ddb = 60.0 * a * (1.0 - 3.0 * a + 2.0 * a * a)
    return b, I, db, ddb


class StancePlanner:
    def __init__(self, cfg: Optional[StanceConfig] = None):
        self.cfg = cfg or StanceConfig()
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
    def profile(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CoM reference position, velocity, acceleration (world xy) t seconds into the push."""
        t = float(np.clip(t, 0.0, self.T))
        Tu, Th, Td = self.T_up, self.T_hold, self.T_down
        if t < Tu:
            b, I, db, ddb = _ramp(t / Tu)
            p, w, dw = Tu * I, b, db / Tu
        elif t < Tu + Th:
            p, w, dw = 0.5 * Tu + (t - Tu), 1.0, 0.0
        else:
            tau = t - Tu - Th
            b, I, db, ddb = _ramp(tau / Td)
            p, w, dw = 0.5 * Tu + Th + tau - Td * I, 1.0 - b, -db / Td
        return self._shift0 + self.v_cmd * p, self.v_cmd * w, self.v_cmd * dw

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


if __name__ == "__main__":
    sp = StancePlanner()
    sp.begin(np.array([0.10, 0.0]), 0.2, 0.3, 0.1)
    print("expected displacement", 0.10 * (0.1 + 0.3 + 0.05))
    for t in (0.0, 0.1, 0.2, 0.35, 0.5, 0.55, 0.6):
        p, v, a = sp.profile(t)
        print(f"t={t:.2f} pos={p[0]:.4f} vel={v[0]:.4f} acc={a[0]:.4f}")
    sp.t = 0.1
    print("push f_x per foot @0.1s:", sp.push_forces(np.ones(4, bool), 12.0)[:, 0])
    ds = 1e-6   # finite-difference checks, one sample in each phase
    for t in (0.1, 0.35, 0.55):
        fd_v = (sp.profile(t + ds)[0] - sp.profile(t - ds)[0]) / (2 * ds)
        fd_a = (sp.profile(t + ds)[1] - sp.profile(t - ds)[1]) / (2 * ds)
        print(f"t={t}: |v-fd|={np.linalg.norm(sp.profile(t)[1]-fd_v):.1e} |a-fd|={np.linalg.norm(sp.profile(t)[2]-fd_a):.1e}")