from enum import IntEnum
from typing import Tuple

import numpy as np

from .planners import StancePlanner


class Phase(IntEnum):
    HOLD = 0   # fixed point (STAND)
    PUSH = 1   # StancePlanner shifts the CoM before the first step
    WALK = 2   # integrated reference, velocity slewed toward the command


class CoMReference:
    """World-frame xy reference for the CoM: hold / push / walk.

    Owns the StancePlanner (the push is just the start of the reference), the integrated walk
    reference and the lag governor. It knows nothing about the scheduler, the mode machine or the
    MPC: Core passes in what it needs at call time (v_goal, holding, push_left_s).
    """

    def __init__(self, stance: StancePlanner, walk_accel_mps2: float, lag_max_m: float):
        self._stance = stance
        self._acc = float(walk_accel_mps2)
        self._lag_max = float(lag_max_m)
        self.lag = 0.0                              # |reference - body| after the last walk step [m] (logging)
        self._phase = Phase.HOLD
        self._hold_xy = np.zeros(2)
        self._base_xy = np.zeros(2)                 # reference at the start of PUSH
        self._ref_xy = np.zeros(2)                  # WALK: reference position
        self._v_ref = np.zeros(2)                   # WALK: reference velocity

    # ------------------------------------------------------------ lifecycle
    def engage(self, xy: np.ndarray) -> None:
        """(Re)start holding at xy. Safe to call again on a re-reset."""
        self._phase = Phase.HOLD
        self._hold_xy = np.asarray(xy, dtype=float).copy()
        self._ref_xy = self._hold_xy.copy()
        self._v_ref = np.zeros(2)
        self._stance.reset()
        self.lag = 0.0

    def begin_push(self, v_goal: np.ndarray) -> None:
        self._stance.reset()
        self._stance.set_command(v_goal)
        self._base_xy = self._hold_xy.copy()
        self._phase = Phase.PUSH

    def update_push(self, dt: float, v_goal: np.ndarray) -> None:
        self._stance.set_command(v_goal)
        self._stance.update(dt)
        self._hold_xy = self._base_xy + self._stance.shift

    def end_push(self) -> None:
        pos, vel, _ = self._stance.reference()
        self._ref_xy = self._base_xy + pos
        self._v_ref = vel.copy()
        self._hold_xy = self._ref_xy.copy()
        self._stance.reset()
        self._phase = Phase.WALK

    def step_walk(self, dt: float, v_goal: np.ndarray, holding: bool, body_xy: np.ndarray) -> None:
        """Slew the reference velocity toward the command and integrate the position. While a foot
        waits for the ground (holding) the reference stops, so the body does not run away from a
        parked gait. Then apply the lag governor: the stance springs and the foot placement are all
        relative to the reference, so it may lead the body by at most lag_max."""
        v_target = np.zeros(2) if holding else v_goal
        dv = v_target - self._v_ref
        n = float(np.linalg.norm(dv))
        step = self._acc * dt
        self._v_ref = v_target.copy() if n <= step else self._v_ref + dv / n * step
        self._ref_xy = self._ref_xy + self._v_ref * dt

        lag = self._ref_xy - body_xy
        self.lag = float(np.linalg.norm(lag))
        if self.lag > self._lag_max:
            self._ref_xy = body_xy + lag * (self._lag_max / self.lag)
        self._hold_xy = self._ref_xy.copy()

    def stop(self) -> None:
        """Walk finished: hold where the reference ended up."""
        self._v_ref = np.zeros(2)
        self._phase = Phase.HOLD

    # ------------------------------------------------------------ queries
    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def ref_xy(self) -> np.ndarray:
        return self._ref_xy

    @property
    def v_ref(self) -> np.ndarray:
        return self._v_ref

    @property
    def push_shift(self) -> np.ndarray:
        """CoM shift the stance legs should follow (zero outside PUSH)."""
        return self._stance.shift.copy() if self._phase == Phase.PUSH else np.zeros(2)

    def at(self, t_ahead: float, v_goal: np.ndarray, holding: bool, push_left_s: float) -> Tuple[np.ndarray, np.ndarray]:
        """Reference (pos, vel) t_ahead seconds from now.
        Pass the CURRENT v_goal / holding / push_left_s: the scheduler has advanced since step_walk()
        ran this tick, and the old code read these at query time too."""
        if self._phase == Phase.PUSH:
            if t_ahead <= push_left_s:
                pos, vel = self._stance.predict(t_ahead, v_goal)
                return self._base_xy + pos, vel
            pos, vel = self._stance.predict(push_left_s, v_goal)
            return self._extrap(self._base_xy + pos, vel, v_goal, t_ahead - push_left_s)
        if self._phase == Phase.WALK:
            v = np.zeros(2) if holding else v_goal
            return self._extrap(self._ref_xy, self._v_ref, v, t_ahead)
        return self._hold_xy.copy(), np.zeros(2)

    def _extrap(self, p: np.ndarray, v: np.ndarray, v_goal: np.ndarray, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Position/velocity t seconds ahead when velocity slews from v to v_goal at the walk acceleration."""
        dv = v_goal - v
        n = float(np.linalg.norm(dv))
        if n < 1e-9:
            return p + v * t, v.copy()
        u, tr = dv / n, n / self._acc
        if t <= tr:
            return p + v * t + 0.5 * self._acc * t * t * u, v + self._acc * t * u
        pr = p + v * tr + 0.5 * self._acc * tr * tr * u
        return pr + v_goal * (t - tr), v_goal.copy()