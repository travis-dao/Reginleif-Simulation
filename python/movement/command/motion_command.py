from dataclasses import dataclass
import numpy as np
from ..util.math import wrap
from ..util.const import EPSILON

@dataclass(frozen=True)
class MotionSnap:
    """Frozen per-tick view; modes, planners and the CoM reference read this."""
    vel_heading: np.ndarray   # (2,) commanded velocity, heading frame
    v_world: np.ndarray       # (2,) same, world frame; zeros when not moving
    rot2: np.ndarray          # (2,2) heading -> world
    yaw: float                # yaw_des, same 2π branch as measured yaw
    moving: bool
    speed: float              # 0 when not moving

class MotionCommand:
    def __init__(self, vel_limit: float):
        self.vel_limit = float(vel_limit)
        self._vel = np.zeros(2)
        self.yaw = 0.0
        self.inhibit = False          # set by Core (e.g. touchdown fault)

    def set_velocity(self, v) -> None:
        v = np.asarray(v, float).reshape(2).copy()
        n = np.linalg.norm(v)
        if n > self.vel_limit:
            v *= self.vel_limit / n
        self._vel = v

    def engage(self, measured_yaw: float) -> None:
        self.yaw = measured_yaw

    def begin_tick(self, measured_yaw: float, inhibit: bool) -> MotionSnap:
        self.yaw = measured_yaw + wrap(self.yaw - measured_yaw)  # unwrap
        self.inhibit = inhibit
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        rot2 = np.array([[c, -s], [s, c]])
        moving = (not inhibit) and np.linalg.norm(self._vel) > EPSILON
        v = self._vel.copy() if moving else np.zeros(2)
        return MotionSnap(vel_heading=v, v_world=rot2 @ v, rot2=rot2, yaw=self.yaw, moving=moving, speed=float(np.linalg.norm(v)))