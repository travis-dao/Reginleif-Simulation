from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Optional, Tuple

import numpy as np

from ..mpc.mpc import NUM_LEGS


class TD(IntEnum):
    """Per-leg touchdown state (only meaningful while the leg is late: past its scheduled touchdown, no contact)."""
    NONE = 0    # normal swing / stance
    PROBE = 1   # swing is over but no confirmed contact: keep reaching below the nominal ground
    RETRY = 2   # probe timed out: lift and re-place the foot near its neutral position


@dataclass
class TouchdownConfig:
    confirm_s: float = 0.010
    overshoot_m: float = 0.005
    probe_descent_mps: float = 0.25    # was 0.1: too slow to find the ground inside a short grace window
    probe_max_depth_m: float = 0.03
    timeout_s: float = 0.12
    retry_s: float = 0.25
    max_retries: int = 2


class TouchdownMonitor:
    """Confirms landings from measured contact and drives the probe/retry behavior
    for every late foot (the scheduler flags it in `late`; the clock may keep running for
    max_late_s, then parks, but the leg keeps reaching down the whole time)."""

    def __init__(self, cfg: TouchdownConfig = TouchdownConfig(), detector=None):
        self.cfg = cfg
        self.detector = detector
        self.fault = False

        # logs
        self.contact = np.ones(NUM_LEGS, dtype=bool)
        self.force_n = np.zeros(NUM_LEGS)

        self._meas: Optional[np.ndarray] = None
        self._fn = np.zeros(NUM_LEGS)
        self._contact_t = np.zeros(NUM_LEGS)
        self._state = np.zeros(NUM_LEGS, dtype=int)
        self._t_wait = np.zeros(NUM_LEGS)
        self._t_retry = np.zeros(NUM_LEGS)
        self._retries = np.zeros(NUM_LEGS, dtype=int)

    # ---- input
    def sense(self, data) -> None:
        if self.detector is None:
            raise RuntimeError("TouchdownMonitor was built without a contact_detector")
        self.feed(self.detector.update(data), self.detector.normal_force)

    def feed(self, contact, normal_force=None) -> None:
        self._meas = np.asarray(contact, dtype=bool).reshape(NUM_LEGS).copy()
        self._fn = (np.zeros(NUM_LEGS) if normal_force is None
                    else np.asarray(normal_force, dtype=float).reshape(NUM_LEGS).copy())

    # ---- per tick
    def track(self, dt: float) -> Optional[np.ndarray]:
        """Returns which landings may be granted this tick (None = no detector, trust the schedule)."""
        if self._meas is None:
            return None
        self._contact_t = np.where(self._meas, self._contact_t + dt, 0.0)
        self.contact = self._meas.copy()
        self.force_n = self._fn.copy()
        return self._contact_t >= self.cfg.confirm_s

    # ---- leg events
    def on_touchdown(self, i: int) -> None:
        self._state[i] = TD.NONE

    def on_liftoff(self, i: int) -> None:
        self._retries[i] = 0

    # ---- late leg
    def reference(self, i: int, dt: float, swing, plan_retry: Callable[[int, float], None]) -> Tuple[np.ndarray, np.ndarray]:
        """Advance late leg i's FSM one tick and return its swing reference (p, v). Starts from the swing target
        (already overshoot_m below ground), holds xy and descends at probe_descent_mps up to probe_max_depth_m."""
        retry_u = self._advance(i, dt, plan_retry)
        if retry_u is not None:
            return swing.sample(i, retry_u)
        c = self.cfg
        depth = min(c.probe_max_depth_m, c.probe_descent_mps * self._t_wait[i])
        p = swing.target[i].copy()
        p[2] -= depth
        v = np.zeros(3)
        if depth < c.probe_max_depth_m:
            v[2] = -c.probe_descent_mps
        return p, v

    def _advance(self, i, dt, plan_retry) -> Optional[float]:
        c = self.cfg
        if self._state[i] == TD.NONE:
            self._state[i], self._t_wait[i] = TD.PROBE, 0.0

        if self._state[i] == TD.PROBE:
            self._t_wait[i] += dt
            if self._t_wait[i] > c.timeout_s:
                if self._retries[i] < c.max_retries:
                    self._retries[i] += 1
                    plan_retry(i, c.retry_s)
                    self._state[i], self._t_retry[i] = TD.RETRY, 0.0
                else:
                    self.fault = True

        if self._state[i] == TD.RETRY:
            self._t_retry[i] += dt
            u = min(1.0, self._t_retry[i] / c.retry_s)
            if u >= 1.0:
                self._state[i], self._t_wait[i] = TD.PROBE, 0.0
            return u
        return None