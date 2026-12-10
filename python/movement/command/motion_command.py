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
    def __init__(self, vel_limit, yaw_rate_limit=0.4, yaw_accel=1.0, max_yaw_lag=0.15, leg_radius_m=0.12):
        self.vel_limit = float(vel_limit)
        self._vel = np.zeros(2)
        self.yaw = 0.0
        self.inhibit = False          # set by Core (e.g. touchdown fault)
        self._wz_cmd = 0.0
        self.wz = 0.0                      # slewed
        self.yaw_rate_limit, self.yaw_accel = yaw_rate_limit, yaw_accel
        self.max_yaw_lag, self.leg_radius = max_yaw_lag, leg_radius_m

    def set_velocity(self, v, yaw_rate: float = 0.0) -> None:
        v = np.asarray(v, float).reshape(2).copy()
        n = np.linalg.norm(v)
        if n > self.vel_limit:
            v *= self.vel_limit / n
        self._vel = v
        self._wz_cmd = float(np.clip(yaw_rate, -self.yaw_rate_limit, self.yaw_rate_limit))


    def engage(self, measured_yaw: float) -> None:
        self.yaw = measured_yaw

    def begin_tick(self, measured_yaw, dt, inhibit, turn_ok):
        yaw = measured_yaw + wrap(self.yaw - measured_yaw)
        self.inhibit = inhibit

        # turn only in WALK, and not while a foot is parked (like the CoM reference)
        target = self._wz_cmd if (turn_ok and not inhibit) else 0.0
        step = self.yaw_accel * dt
        self.wz += float(np.clip(target - self.wz, -step, step))
        yaw += self.wz * dt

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