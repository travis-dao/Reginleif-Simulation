import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from .leg_config import (BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM, Offset, Theta3, Vec3)

from .movement import IK
from .limits import ServoConfig


class LegState(Enum):
    HOLD = auto()     # initial pose: foot pinned to neutral (before the first scheduler tick)
    SWING = auto()
    STANCE = auto()   # sweeping at stance_vel; zero velocity == holding the foot in place


@dataclass
class FootPositionState:
    curr: Vec3
    target: Vec3
    swing_start: Vec3
    swing_target: Vec3
    stance_start: Vec3
    stance_target: Vec3


def clamp_to_limits(angles_deg: Theta3, leg_idx: int) -> Theta3:
    lim = ServoConfig.limits[leg_idx]
    return Theta3(
        lim.coxa.clamp(angles_deg.coxa),
        lim.femur.clamp(angles_deg.femur),
        lim.tibia.clamp(angles_deg.tibia),
    )

def _is_right_leg(leg_id: int) -> bool: return leg_id == 1 or leg_id == 2


class Leg:
    """One leg. It does NOT decide when to swing: the GaitScheduler does, and the controller
    passes (in_stance, progress) every tick. The leg just follows:
        stance -> sweep the foot at stance_vel (ground-fixed), never past the rear limit
        swing  -> smoothstep to the landing point, parabolic clearance, driven by `progress`
    """
    MPC_OFFSET_TAU_S = 0.025  # low-pass time constant of the MPC foot offset

    def __init__(self, leg_id: int):
        neutral = Offset.neutral_foot_pos_lf[leg_id]

        self.id = leg_id

        self.foot_state = FootPositionState(
            curr=neutral.copy(),
            target=neutral.copy(),
            swing_start=neutral.copy(),
            swing_target=neutral.copy(),
            stance_start=neutral.copy(),
            stance_target=neutral.copy(),
        )

        self.swing_phase = 0.0          # 0..1, mirrors the scheduler's progress while swinging
        self.stance_phase = 0.0         # debug only
        self.swing_s = 0.0              # duration of the current swing (from the scheduler)
        self.step_height_mm = 40.0      # clearance of the current gait
        self.leg_state = LegState.HOLD
        self.servo_angles_deg = Theta3()

        self.mpc_offset_lf = Vec3(0.0, 0.0, 0.0)
        self._mpc_offset_cmd = Vec3(0.0, 0.0, 0.0)

        self.stance_vel = Vec3(0.0, 0.0, 0.0)   # mm/s: live sweep velocity
        self.step_vec = Vec3(0.0, 0.0, 0.0)     # mm: foot displacement over one stance (gait geometry)

        self._move_leg()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def is_grounded(self) -> bool:
        return self.leg_state != LegState.SWING

    def get_current_leg_pos(self) -> Vec3:
        return self.foot_state.curr

    def set_stance(self, vel: Vec3, step: Vec3) -> None:
        self.stance_vel = vel.copy()
        self.step_vec = step.copy()

    def get_rear_pos(self) -> Vec3:
        p = Offset.neutral_foot_pos_lf[self.id].copy()
        p.x -= self.step_vec.x / 2.0
        p.y -= self.step_vec.y / 2.0
        return p

    def get_nominal_landing_pos(self) -> Vec3:
        p = Offset.neutral_foot_pos_lf[self.id].copy()
        p.x += self.step_vec.x / 2.0
        p.y += self.step_vec.y / 2.0
        return p

    def swing_time_remaining_s(self) -> float:
        if self.leg_state != LegState.SWING:
            return 0.0
        return (1.0 - self.swing_phase) * self.swing_s

    def set_mpc_offset(self, offset_lf: Vec3) -> None:
        self._mpc_offset_cmd = offset_lf.copy()

    def start_swing(self, target_pos_lf: Vec3) -> None:
        self.foot_state.swing_start = self.foot_state.target.copy()
        self.foot_state.swing_target = target_pos_lf.copy()
        self.swing_phase = 0.0
        self._set_state(LegState.SWING)

    def start_stance(self) -> None:
        self.foot_state.stance_start = self.foot_state.target.copy()
        self.foot_state.stance_target = self.get_rear_pos()
        self.stance_phase = 0.0
        self._set_state(LegState.STANCE)

    def get_state(self) -> LegState:
        return self.leg_state

    def update(self, dt_s: float, in_stance: bool, progress: float, swing_s: float, step_height_mm: float, landing: Optional[Vec3] = None) -> Theta3:
        """in_stance / progress / swing_s come from GaitScheduler.leg_phase / swing_s_for.
        `landing` overrides the swing target chosen at liftoff (used by recentering)."""
        self.swing_s = swing_s
        self.step_height_mm = step_height_mm

        if in_stance:
            if self.leg_state != LegState.STANCE:
                if self.leg_state == LegState.SWING:      # touchdown: land exactly on target
                    self.foot_state.target = self.foot_state.swing_target.copy()
                self.start_stance()
            self._update_stance(dt_s)
        else:
            if self.leg_state != LegState.SWING:          # liftoff
                self.start_swing(landing if landing is not None else self.get_nominal_landing_pos())
            self._update_swing(progress)

        # low-pass the MPC offset; swing legs carry no ground force -> decay to 0
        zero = Vec3(0.0, 0.0, 0.0)
        cmd = zero if self.leg_state == LegState.SWING else self._mpc_offset_cmd
        alpha = 1.0 - math.exp(-dt_s / self.MPC_OFFSET_TAU_S)
        self.mpc_offset_lf = self.mpc_offset_lf + (cmd - self.mpc_offset_lf) * alpha

        # nominal gait position: never modified by MPC
        p_ik = self.foot_state.target.copy()

        # curr = where the foot is commanded (trajectory + MPC offset)
        self.foot_state.curr = p_ik + self.mpc_offset_lf

        self._move_leg()

        return self.servo_angles_deg

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _set_state(self, state: LegState) -> None:
        self.leg_state = state

    def _move_leg(self) -> None:
        angles = None

        target = self.foot_state.curr.copy()
        target.y *= -1.0 if _is_right_leg(self.id) else 1.0  # flip y for right-side legs
        angles = IK.solve(target, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM)

        if angles is not None:
            # flip angles for reverse-mounted servos (left side)
            if not _is_right_leg(self.id):
                angles = IK.invert_angles(angles)
        else:
            print("ik failed")

        self.servo_angles_deg = angles

    def _update_stance(self, dt_s: float) -> None:
        foot = self.foot_state.target
        rear = self.get_rear_pos()
        sv = self.stance_vel
        # keep sweeping only while the rear limit is still ahead of the foot
        if (rear.x - foot.x) * sv.x + (rear.y - foot.y) * sv.y > 0.0:
            foot.x += sv.x * dt_s
            foot.y += sv.y * dt_s
        start = self.foot_state.stance_start
        span = math.hypot(rear.x - start.x, rear.y - start.y)
        done = math.hypot(foot.x - start.x, foot.y - start.y)
        self.stance_phase = 1.0 if span <= 1e-6 else min(done / span, 1.0)   # debug only

    def _update_swing(self, progress: float) -> None:
        t = min(max(progress, 0.0), 1.0)
        self.swing_phase = t
        start = self.foot_state.swing_start
        target = self.foot_state.swing_target
        foot = self.foot_state.target

        # Smooth interpolation with zero horizontal velocity at both endpoints.
        s = t * t * (3.0 - 2.0 * t)

        foot.x = start.x + s * (target.x - start.x)
        foot.y = start.y + s * (target.y - start.y)

        # Parabolic clearance arc: zero at both endpoints, maximum at midpoint.
        clearance = 4.0 * self.step_height_mm * t * (1.0 - t)
        foot.z = start.z + t * (target.z - start.z) + clearance