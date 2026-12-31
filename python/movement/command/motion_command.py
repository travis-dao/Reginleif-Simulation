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
    yaw_rate: float           # slewed yaw rate actually being applied [rad/s]
    gait_speed: float         # worst-case foot speed, used to pick the gait period

class MotionCommand:
    def __init__(self, vel_limit, yaw_rate_limit=np.deg2rad(50.0), yaw_accel=5.0, max_yaw_lag=0.15,
                 leg_radius_m=0.12, stand_yaw_limit=np.deg2rad(15.0)):
        self.vel_limit = float(vel_limit)
        self._vel = np.zeros(2)
        self.yaw = 0.0
        self.inhibit = False          # set by Core (e.g. touchdown fault)
        self._wz_cmd = 0.0
        self.wz = 0.0                      # slewed
        self.yaw_rate_limit, self.yaw_accel = yaw_rate_limit, yaw_accel
        self.max_yaw_lag, self.leg_radius = max_yaw_lag, leg_radius_m
        self.yaw_anchor = 0.0
        self.stand_yaw_limit = stand_yaw_limit
        self.turn_request = 0              # +1 / -1: standing and pushing past the limit (left / right)

    def set_velocity(self, v, yaw_rate: float = 0.0) -> None:
        v = np.asarray(v, float).reshape(2).copy()
        n = np.linalg.norm(v)
        if n > self.vel_limit:
            v *= self.vel_limit / n
        self._vel = v
        self._wz_cmd = float(np.clip(yaw_rate, -self.yaw_rate_limit, self.yaw_rate_limit))


    @property
    def turn_dir(self) -> int:
        """Direction of the commanded yaw rate: +1 left, -1 right, 0 none"""
        return 0 if abs(self._wz_cmd) <= EPSILON else (1 if self._wz_cmd > 0 else -1)

    def engage(self, measured_yaw: float) -> None:
        self.yaw = self.yaw_anchor = measured_yaw

    def set_anchor(self, yaw: float) -> None:
        self.yaw_anchor = yaw

    def begin_tick(self, measured_yaw, dt, inhibit, turn_ok, stand_turn_ok=False, rate_limit=None):
        yaw = measured_yaw + wrap(self.yaw - measured_yaw)
        self.inhibit = inhibit

        can_turn = (turn_ok or stand_turn_ok) and not inhibit
        target = self._wz_cmd if can_turn else 0.0
        if rate_limit is not None:
            target = float(np.clip(target, -rate_limit, rate_limit))
        self.turn_request = 0
        step = self.yaw_accel * dt
        self.wz += float(np.clip(target - self.wz, -step, step))
        yaw += self.wz * dt

        if stand_turn_ok:                                   # standing look-around: stay within ±limit of the anchor
            anchor = measured_yaw + wrap(self.yaw_anchor - measured_yaw)
            lo, hi = anchor - self.stand_yaw_limit, anchor + self.stand_yaw_limit
            if (yaw >= hi and self.wz > 0) or (yaw <= lo and self.wz < 0):
                self.wz = 0.0                               # don't keep winding the rate into the limit
            yaw = float(np.clip(yaw, lo, hi))
            d = self.turn_dir
            if (d > 0 and yaw >= hi - 1e-9) or (d < 0 and yaw <= lo + 1e-9):
                self.turn_request = d

        err = yaw - measured_yaw                               # lag governor
        if abs(err) > self.max_yaw_lag:
            yaw = measured_yaw + np.sign(err) * self.max_yaw_lag
        self.yaw = yaw

        c, s = np.cos(yaw), np.sin(yaw)
        rot2 = np.array([[c, -s], [s, c]])
        moving = (not inhibit) and (np.linalg.norm(self._vel) > EPSILON or abs(self._wz_cmd) > EPSILON)
        v = self._vel.copy() if moving else np.zeros(2)
        speed = float(np.linalg.norm(v))
        wz_c = self._wz_cmd if moving else 0.0
        return MotionSnap(vel_heading=v, v_world=rot2 @ v, rot2=rot2, yaw=yaw, 
                          moving=moving, speed=speed, yaw_rate=self.wz, gait_speed=speed + abs(wz_c) * self.leg_radius)