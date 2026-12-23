from typing import Tuple

import numpy as np

from ..util.const import EPSILON
from ..config import WALK_SPEED_M, RUN_SPEED_M
from .contact_scheduler import ContactScheduler
from ..trajectory.planners import SwingPlanner


class GaitPolicy:
    """Commanded speed -> gait name and period. Core says how fast we want to go;
      this decides what the scheduler should do about it."""

    def __init__(self, scheduler: ContactScheduler, swing: SwingPlanner, walk_gait: str, period_range_s: Tuple[float, float]):
        """scheduler=ContactScheduler(), swing=SwingPlanner()"""
        self.scheduler = scheduler
        self.swing = swing
        self.walk_gait = walk_gait
        self.period_range = (period_range_s[0], period_range_s[1])
        self.period_dbg = -1.0
        self.duty_dbg = -1.0

    def duty_for(self, speed):
        a = np.clip((speed - WALK_SPEED_M) / (RUN_SPEED_M - WALK_SPEED_M), 0.0, 1.0)
        return float(0.75 + a * (self.scheduler.gaits[self.walk_gait].duty - 0.75))

    def period(self, speed: float, latched: bool = False) -> float:
        """Walk-gait period for the given gait_speed [m/s].
        latched=True: the period actually in effect (the scheduler only adopts a new one at phase
        wrap), which is what the MPC preview and announced swings must assume"""
        if latched and self.scheduler.gait.name == self.walk_gait:
            return self.scheduler.period_s
        if speed < EPSILON:
            return float(self.period_range[1])
        duty = self.duty_for(speed)
        self.duty_dbg = duty
        self.period_dbg = float(np.clip(self.swing.cfg.step_length_m / speed / duty, *self.period_range))
        return float(np.clip(self.swing.cfg.step_length_m / speed / duty, *self.period_range))

    def start_walk(self, speed: float, delay_s: float) -> None:
        """Pick the period and schedule the first liftoff"""
        self.scheduler.set_period(self.period(speed))
        self.scheduler.duty_cmd = self.duty_for(speed)
        self.scheduler.set_gait(self.walk_gait, delay_s=delay_s)

    def update(self, moving: bool, speed: float) -> None:
        """While walking: speed follows the command (latched at phase wrap); a zero command stops the gait"""
        if moving:
            self.scheduler.set_period(self.period(speed))
            self.scheduler.duty_cmd = self.duty_for(speed)
        if moving and self.scheduler.is_stopping:                   # new command while stopping: keep walking
            self.scheduler.set_gait(self.walk_gait)
        elif not moving and not self.scheduler.is_stopping and self.scheduler.is_walking:
            self.scheduler.set_gait("stand")                        # swings finish, then the scheduler -> stand