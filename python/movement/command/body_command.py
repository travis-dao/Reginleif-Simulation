from typing import Tuple
from dataclasses import dataclass

import numpy as np

from ..util.math import slew

@dataclass
class BodyCommandConfig:
    z_range_m: Tuple[float, float] = (0.15, 0.30)
    z_rate_mps: float = 0.2
    attitude_rate_rps: float = 0.2
    attitude_limit_rad: float = 0.5

class BodyCommand:
    """Operator height/attitude commands and the rate-limited references derived from them."""

    def __init__(self, cfg:BodyCommandConfig = BodyCommandConfig()):
        self.z_range = cfg.z_range_m
        self.z_rate = cfg.z_rate_mps
        self.attitude_rate = cfg.attitude_rate_rps
        self.attitude_limit = cfg.attitude_limit_rad

        self.z_cmd = self.z_ref = 0.0
        self.roll_cmd = self.pitch_cmd = 0.0
        self.roll_ref = self.pitch_ref = 0.0

        self.roll_trim = self.pitch_trim = 0.0
        self.ki_att = 1.2                      # 1/s; start low
        self.trim_limit = np.deg2rad(5.0)      # anti-windup clamp

    def set_height(self, z_m: float) -> None:
        self.z_cmd = float(np.clip(z_m, *self.z_range))

    def set_attitude(self, roll_rad: float, pitch_rad: float) -> None:
        lim = self.attitude_limit
        self.roll_cmd = float(np.clip(roll_rad, -lim, lim))
        self.pitch_cmd = float(np.clip(pitch_rad, -lim, lim))

    def latch_height(self, z_m: float) -> None:
        """Jump command and reference to z_m (no slew)."""
        self.z_cmd = self.z_ref = z_m

    def update(self, dt: float) -> None:
        self.z_ref = slew(self.z_ref, self.z_cmd, self.z_rate, dt)
        self.roll_ref = slew(self.roll_ref, self.roll_cmd, self.attitude_rate, dt)
        self.pitch_ref = slew(self.pitch_ref, self.pitch_cmd, self.attitude_rate, dt)


    # ------------------ closed loop attitude ------------------
    @property
    def roll_mpc(self) -> float:
        return self.roll_ref + self.roll_trim

    @property
    def pitch_mpc(self) -> float:
        return self.pitch_ref + self.pitch_trim

    def reset_trim(self) -> None:
        self.roll_trim = self.pitch_trim = 0.0

    def update_trim(self, dt: float, roll: float, pitch: float, enabled: bool) -> None:
        """Slow integral action on attitude error. Error is measured against the slewed
        reference (not including the trim), so the trim only removes steady-state offset."""
        # don't integrate while the slew is still moving, or you'd integrate the transient lag
        settled = (abs(self.pitch_ref - self.pitch_cmd) < 1e-3 and
                   abs(self.roll_ref - self.roll_cmd) < 1e-3)
        if not (enabled and settled):
            return
        lim = self.trim_limit
        self.pitch_trim = float(np.clip(self.pitch_trim + self.ki_att * (self.pitch_ref - pitch) * dt, -lim, lim))
        self.roll_trim = float(np.clip(self.roll_trim + self.ki_att * (self.roll_ref - roll) * dt, -lim, lim))