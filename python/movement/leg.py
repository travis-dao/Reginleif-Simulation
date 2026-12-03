from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from .leg_config import Offset, Vec3


class LegState(Enum):
    HOLD = auto()     # initial state before the first scheduler tick (treated as stance)
    SWING = auto()
    STANCE = auto()


@dataclass
class FootPositionState:
    curr: Vec3            # measured foot position (FK of measured joint angles)
    target: Vec3          # desired foot position; in stance it simply equals the measurement
    swing_start: Vec3
    swing_target: Vec3


class Leg:
    def __init__(self, leg_id: int):
        neutral = Offset.neutral_foot_pos_lf[leg_id]
        self.id = leg_id

        self.foot_state = FootPositionState(
            curr=neutral.copy(),
            target=neutral.copy(),
            swing_start=neutral.copy(),
            swing_target=neutral.copy(),
        )
        self.target_vel_mm_s = Vec3(0.0, 0.0, 0.0)   # desired foot velocity (0 in stance)

        self.swing_phase = 0.0
        self.swing_s = 0.0
        self.step_height_mm = 40.0
        self.leg_state = LegState.HOLD

        self.step_x_mm = 0.0                         # base step length (stride over one stance), mm
        self.reach_mm = 60.0                         # max landing offset from neutral (x and y), mm

        # capture-point / Raibert velocity feedback added to the landing point (leg frame, mm)
        self.fb_mm = np.zeros(2)
        self.fb_limit_mm = 30.0
        self.retarget_until = 0.8                    # freeze the landing point after this swing progress

        # reach down when the foot is late (scheduler progress saturated at 1)
        self.reach_down_mm_s = 400.0
        self.reach_down_max_mm = 50.0

    # ------------------------------------------------------------------
    def is_grounded(self) -> bool:
        return self.leg_state != LegState.SWING

    def get_current_leg_pos(self) -> Vec3:
        return self.foot_state.curr

    def set_step(self, step_x_mm: float) -> None:
        self.step_x_mm = step_x_mm

    def set_reach(self, reach_mm: float) -> None:
        self.reach_mm = reach_mm

    def set_velocity_feedback(self, dx_mm: float, dy_mm: float) -> None:
        self.fb_mm = np.clip([dx_mm, dy_mm], -self.fb_limit_mm, self.fb_limit_mm)

    def get_nominal_landing_pos(self) -> Vec3:
        """neutral + base step/2 (feedforward) + Raibert velocity feedback, clamped to the reach."""
        p = Offset.neutral_foot_pos_lf[self.id].copy()
        r = self.reach_mm
        p.x += float(np.clip(self.step_x_mm / 2.0 + self.fb_mm[0], -r, r))
        p.y += float(np.clip(self.fb_mm[1], -r, r))
        return p

    def get_landing_pos(self) -> Vec3:
        """What the MPC should plan against: the committed target while swinging, so the MPC
        and the leg agree even if the feedback changes mid-swing."""
        if self.leg_state == LegState.SWING:
            return self.foot_state.swing_target
        return self.get_nominal_landing_pos()

    def swing_time_remaining_s(self) -> float:
        if self.leg_state != LegState.SWING:
            return 0.0
        return (1.0 - self.swing_phase) * self.swing_s

    def start_swing(self, target_pos_lf: Vec3) -> None:
        self.foot_state.swing_start = self.foot_state.target.copy()
        self.foot_state.swing_target = target_pos_lf.copy()
        self.swing_phase = 0.0
        self.leg_state = LegState.SWING

    def update(self, in_stance: bool, progress: float, swing_s: float, step_height_mm: float,
               measured_lf: Vec3, overdue_s: float = 0.0) -> None:
        self.swing_s = swing_s
        self.step_height_mm = step_height_mm

        if in_stance:
            self.leg_state = LegState.STANCE
            self.foot_state.target = measured_lf.copy()
            self.target_vel_mm_s = Vec3(0.0, 0.0, 0.0)
        else:
            if self.leg_state != LegState.SWING:                  # liftoff from the measured foot
                self.foot_state.target = measured_lf.copy()
                self.start_swing(self.get_nominal_landing_pos())
            if progress < self.retarget_until:                    # live capture target, frozen near touchdown
                self.foot_state.swing_target = self.get_nominal_landing_pos()
            self._update_swing(progress)
            # late touchdown: push the target below the ground until the foot loads
            self.foot_state.target.z -= min(self.reach_down_mm_s * overdue_s, self.reach_down_max_mm)

        self.foot_state.curr = measured_lf.copy()

    # ------------------------------------------------------------------
    def _update_swing(self, progress: float) -> None:
        t = min(max(progress, 0.0), 1.0)
        self.swing_phase = t
        start = self.foot_state.swing_start
        target = self.foot_state.swing_target
        foot = self.foot_state.target
        h = self.step_height_mm

        s = t * t * (3.0 - 2.0 * t)                       # zero horizontal velocity at both ends
        foot.x = start.x + s * (target.x - start.x)
        foot.y = start.y + s * (target.y - start.y)
        foot.z = start.z + t * (target.z - start.z) + 4.0 * h * t * (1.0 - t)

        # analytic time derivative (t = elapsed / swing_s), mm/s
        T = max(self.swing_s, 1e-3)
        ds = 6.0 * t * (1.0 - t)
        self.target_vel_mm_s = Vec3(
            (target.x - start.x) * ds / T,
            (target.y - start.y) * ds / T,
            ((target.z - start.z) + 4.0 * h * (1.0 - 2.0 * t)) / T,
        )