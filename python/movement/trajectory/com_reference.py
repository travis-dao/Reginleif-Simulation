from enum import IntEnum
from typing import Tuple

import numpy as np


class Phase(IntEnum):
    HOLD = 0   # fixed point (STAND)
    DELAY = 1   # StancePlanner shifts the CoM before the first step
    WALK = 2   # integrated reference, velocity slewed toward the command


class CoMReference:
    """World-frame xy reference for the CoM: hold / walk."""

    def __init__(self, walk_accel_mps2: float, max_lag_m: float):
        self._max_accel = float(walk_accel_mps2)    # max acceleration used to slew the reference velocity [m/s^2]
        self._max_lag = float(max_lag_m)            # max allowed distance the reference may lead the body [m]
        self.lag = 0.0                              # |reference - body| after the last walk step [m] (logging)
        self.lag_x = 0.0
        self._phase = Phase.HOLD                    # start in the HOLD phase
        self._hold_xy = np.zeros(2)                 # xy point to hold (also follows the reference in PUSH/WALK)
        self._ref_xy = np.zeros(2)                  # WALK: reference position
        self._v_ref = np.zeros(2)                   # WALK: reference velocity

    # ------------------------------------------------------------ lifecycle
    def engage(self, xy: np.ndarray) -> None:
        """(Re)start holding at xy. Safe to call again on a re-reset."""
        self._phase = Phase.HOLD                              # go back to holding
        self._hold_xy = np.asarray(xy, dtype=float).copy()    # copy the given point as float so we never alias the caller's array
        self._ref_xy = self._hold_xy.copy()                   # walk reference starts exactly at the hold point
        self._v_ref = np.zeros(2)                             # no reference velocity while holding
        self.lag = 0.0                                        # no lag yet (reference == hold point)
        self.lag_x = 0.0

    def begin_delay(self) -> None:
        self._phase = Phase.DELAY

    def begin_walk(self) -> None:
        self._ref_xy = self._hold_xy.copy()
        self._v_ref = np.zeros(2)          # step_walk slews it up at walk_accel
        self._phase = Phase.WALK

    def step_walk(self, dt: float, v_goal: np.ndarray, holding: bool, body_xy: np.ndarray) -> None:
        """Slew the reference velocity toward the command and integrate the position. While a foot
        waits for the ground (holding) the reference stops, so the body does not run away from a
        parked gait. Then apply the lag governor: the stance springs and the foot placement are all
        relative to the reference, so it may lead the body by at most max_lag."""
        v_target = np.zeros(2) if holding else v_goal        # target velocity: stop if a foot is waiting, otherwise the command
        dv = v_target - self._v_ref                          # velocity error to close
        n = float(np.linalg.norm(dv))                        # size of that error [m/s]
        step = self._max_accel * dt                          # biggest velocity change allowed this tick

        # if we can reach the target this tick, snap to it; otherwise move toward it by exactly `step`
        self._v_ref = v_target.copy() if n <= step else self._v_ref + dv / n * step
        self._ref_xy = self._ref_xy + self._v_ref * dt       # integrate velocity into reference position

        lag_vector = self._ref_xy - body_xy                  # vector from the body to the reference (how far it leads)
        self.lag = float(np.linalg.norm(lag_vector))         # store its length for logging
        self.lag_x = lag_vector[0]
        if self.lag > self._max_lag:                         # reference is too far ahead of the body?
            self._ref_xy = body_xy + lag_vector * (self._max_lag / self.lag)  # pull it back to exactly max_lag, same direction
        self._hold_xy = self._ref_xy.copy()                  # keep hold point equal to the (clamped) reference

    def stop(self) -> None:
        """Walk finished: hold where the reference ended up."""
        self._v_ref = np.zeros(2)                   # reference velocity goes to zero
        self._phase = Phase.HOLD                    # _hold_xy already equals _ref_xy, so we just hold there

    # ------------------------------------------------------------ queries
    @property
    def phase(self) -> Phase:
        return self._phase                          # current phase (HOLD / PUSH / WALK), read-only

    @property
    def ref_xy(self) -> np.ndarray:
        return self._ref_xy                         # current walk reference position, read-only

    @property
    def v_ref(self) -> np.ndarray:
        return self._v_ref                          # current walk reference velocity, read-only

    def at(self, t_ahead: float, holding: bool, start_left_s: float, vel_heading, yaw: float, yaw_rate: float) -> Tuple[np.ndarray, np.ndarray]:
        """Reference (pos, vel) t_ahead seconds from now.
        Pass the CURRENT v_goal / holding / start_left_s: the scheduler has advanced since step_walk() ran this tick"""
        if self._phase == Phase.DELAY:
            if t_ahead <= start_left_s:                       # still inside the delay
                return self._hold_xy.copy(), np.zeros(2)
            return self._chain(self._hold_xy, np.zeros(2), vel_heading, yaw, yaw_rate, holding, t_ahead - start_left_s)   # then it walks off from rest
        
        if self._phase == Phase.WALK:                                       # predicting while walking
            return self._chain(self._ref_xy, self._v_ref, vel_heading, yaw, yaw_rate, holding, t_ahead)
        
        return self._hold_xy.copy(), np.zeros(2)                            # HOLD: stay at the hold point with zero velocity

    def _chain(self, p, v, vh, yaw, wz, holding, t, h=0.1):
        n = max(1, int(np.ceil(t / h))); dt = t / n
        for k in range(n):
            yk = yaw + wz*(k+0.5)*dt        # midpoint
            c, s = np.cos(yk), np.sin(yk)
            vg = np.zeros(2) if holding else np.array([[c, -s], [s, c]]) @ vh
            p, v = self._extrapolate(p, v, vg, dt)
        return p, v

    def _extrapolate(self, p: np.ndarray, v: np.ndarray, v_goal: np.ndarray, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Position/velocity t seconds ahead when velocity slews from v to v_goal at the walk acceleration."""
        dv = v_goal - v                                       # velocity change still needed
        n = float(np.linalg.norm(dv))                         # its magnitude [m/s]

        if n < 1e-9:                                          # pretty much already at the goal velocity  -> constant velocity motion
            return p + v * t, v.copy()
        u, t_rem = dv / n, n / self._max_accel                # u: unit direction of the change; t_rem: time needed to finish slewing

        if t <= t_rem:                                        # query time is still within the acceleration phase
            # constant-acceleration kinematics: p + v*t + 1/2*a*t^2 and v + a*t
            return p + v * t + 0.5 * self._max_accel * t * t * u, v + self._max_accel * t * u
        
        pr = p + v * t_rem + 0.5 * self._max_accel * t_rem * t_rem * u # position at the moment the slew finishes
        return pr + v_goal * (t - t_rem), v_goal.copy()       # after that: constant velocity v_goal for the remaining time