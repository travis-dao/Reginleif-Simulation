from typing import Tuple

import numpy as np

from ..util.const import EPSILON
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
        self._period = 0.0

    def period(self, speed: float, latched: bool = False) -> float:
        """Walk-gait period for the given gait_speed [m/s].
        latched=True: the period actually in effect (the scheduler only adopts a new one at phase
        wrap), which is what the MPC preview and announced swings must assume"""
        sch = self.scheduler
        if latched and sch.gait.name == self.walk_gait:
            return sch.period_s
        g = sch.gaits[self.walk_gait]
        if speed < EPSILON:
            return g.period_s
        self._period = float(np.clip(self.swing.cfg.step_length_m / speed / g.duty, *self.period_range))
        return float(np.clip(self.swing.cfg.step_length_m / speed / g.duty, *self.period_range))

    def start_walk(self, speed: float, delay_s: float) -> None:
        """Pick the period and schedule the first liftoff"""
        self.scheduler.set_period(self.period(speed))
        self.scheduler.set_gait(self.walk_gait, delay_s=delay_s)

    def update(self, moving: bool, speed: float) -> None:
        """While walking: speed follows the command (latched at phase wrap); a zero command stops the gait"""
        sch = self.scheduler
        if moving:
            sch.set_period(self.period(speed))
        if moving and sch.is_stopping:                       # new command while stopping: keep walking
            sch.set_gait(self.walk_gait)
        elif not moving and not sch.is_stopping and sch.is_walking:
            sch.set_gait("stand")                            # swings finish, then the scheduler -> stand