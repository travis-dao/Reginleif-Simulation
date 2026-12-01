from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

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
    """One leg = a foot-trajectory generator. It does not produce joint commands.

    The GaitScheduler decides when to swing; LegController passes (in_stance, progress, measured
    foot position) every tick and turns the result into torques.

        stance -> target follows the MEASURED foot (the foot is fixed in the world; the force
                  comes from the MPC), so liftoff starts where the foot really is
        swing  -> smoothstep to the landing point + parabolic clearance, with an analytic
                  target velocity for the Cartesian PD derivative term

    Positions are leg frame (hip origin, body-aligned axes), mm.
    """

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

        self.step_vec = Vec3(0.0, 0.0, 0.0)          # mm: foot displacement over one stance

    # ------------------------------------------------------------------
    def is_grounded(self) -> bool:
        return self.leg_state != LegState.SWING

    def get_current_leg_pos(self) -> Vec3:
        """Measured foot position, leg frame, mm."""
        return self.foot_state.curr

    def set_step(self, step: Vec3) -> None:
        self.step_vec = step.copy()

    def get_nominal_landing_pos(self) -> Vec3:
        p = Offset.neutral_foot_pos_lf[self.id].copy()
        p.x += self.step_vec.x / 2.0
        p.y += self.step_vec.y / 2.0
        return p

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
               measured_lf: Vec3, landing: Optional[Vec3] = None) -> None:
        """in_stance / progress / swing_s come from GaitScheduler.leg_phase / swing_s_for.
        measured_lf = foot position from FK of the measured joint angles (mm, leg frame).
        `landing` overrides the swing target chosen at liftoff (used by recentering)."""
        self.swing_s = swing_s
        self.step_height_mm = step_height_mm

        if in_stance:
            self.leg_state = LegState.STANCE
            self.foot_state.target = measured_lf.copy()
            self.target_vel_mm_s = Vec3(0.0, 0.0, 0.0)
        else:
            if self.leg_state != LegState.SWING:                  # liftoff from the measured foot
                self.foot_state.target = measured_lf.copy()
                self.start_swing(landing if landing is not None else self.get_nominal_landing_pos())
            self._update_swing(progress)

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