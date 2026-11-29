from typing import List, Optional
import math

from movement.motion.gait import Gait, GaitScheduler, STAND, WALK
from movement.motion.mpc import State

from .leg import Leg
from .leg_config import Offset, Theta3, Vec3
from .movement import LegDriver

NUM_SERVOS = 12


def leg_to_body_frame(leg: int, foot_pos_lf: Vec3) -> Vec3:
    """Leg-frame foot position -> body-frame position."""
    return Offset.leg_base_pos_bf[leg] + foot_pos_lf


def body_to_leg_frame(leg: int, foot_pos_bf: Vec3) -> Vec3:
    return foot_pos_bf - Offset.leg_base_pos_bf[leg]


class LegController:
    """Drives the four legs from a GaitScheduler (single source of truth for contact).
    The MPC reads the same scheduler through contact_table(), so legs and MPC never disagree.
    """

    def __init__(self, model, data, gait: Gait = STAND, moving_gait: Gait = WALK):
        self.legs: List[Optional[Leg]] = [None] * 4
        self.driver: LegDriver = LegDriver(model, data, debug=False)

        self.target_angles: List[Theta3] = [Theta3() for _ in range(4)]
        self.target_angles_buffer: List[float] = [0.0] * NUM_SERVOS

        self.scheduler = GaitScheduler(gait)
        # gait used whenever the body is commanded to move (STAND is never a moving gait)
        self.moving_gait: Gait = gait if not gait.is_stand else (moving_gait if not moving_gait.is_stand else WALK)

        self._nom_bf = [leg_to_body_frame(i, Offset.neutral_foot_pos_lf[i]) for i in range(4)]
        self.max_step_y_mm = 100.0           # tune: sideways reach of the coxa
        self.a_v_mm_s2 = 300.0               # twist slew limits, tune
        self.a_w_rad_s2 = 0.5
        self._cmd = (0.0, 0.0)               # requested (v mm/s, w rad/s)
        self._v = 0.0                        # achieved sweep twist
        self._w = 0.0
        self._geom = (0.0, 0.0)              # twist that defines step geometry

        self._state = State()
        self.body_roll = 0.0
        self.body_pitch = 0.0

        for i in range(4):
            self.legs[i] = Leg(i)

    # --------------------------- commands ---------------------------
    def set_body_command(self, v_mm_s: float, w_rad_s: float) -> None:
        self._cmd = (v_mm_s, w_rad_s)

    def body_twist(self):
        """Achieved (v mm/s, w rad/s) the stance feet are producing now."""
        return self._v, self._w

    def request_gait(self, gait: Gait) -> None:
        """Queue a gait. Applied at the next cycle boundary (immediately from STAND)."""
        if not gait.is_stand:
            self.moving_gait = gait
        self.scheduler.request(gait)

    def request_start(self) -> None:
        self.request_gait(self.moving_gait)

    def request_stop(self) -> None:
        self.request_gait(STAND)

    def is_idle(self) -> bool:
        """STAND, nothing pending, and every swing has landed."""
        return self.scheduler.settled()

    @property
    def current_gait(self) -> Gait:
        return self.scheduler.gait

    # --------------------------- queries ---------------------------
    def stance_flags(self) -> List[bool]:
        """Actual per-leg stance state (True = foot on the ground) -- estimator input."""
        return [leg.is_grounded() for leg in self.legs]

    def get_swing_leg(self) -> int:
        """First leg currently in swing, -1 if all planted (kept for debugging / compat)."""
        for i, leg in enumerate(self.legs):
            if not leg.is_grounded():
                return i
        return -1

    def contact_table(self, n: int, dt: float) -> List[List[bool]]:
        """MPC contact schedule: contact[k][leg], sampled at the middle of each MPC step."""
        return [self.scheduler.contact_at((k + 0.5) * dt) for k in range(n)]

    def swing_time_remaining_s(self, i: int) -> float:
        return self.legs[i].swing_time_remaining_s()

    # --------------------------- update ---------------------------
    def update(self, dt_s: float, state: State | None = None):
        if state is not None:
            self._state = state

        self.scheduler.advance(dt_s)
        self._update_twist(dt_s)

        step_h = self.scheduler.gait.step_height_mm
        for i in range(4):
            in_stance, progress = self.scheduler.leg_phase(i)
            self.target_angles[i] = self.legs[i].update(
                dt_s, in_stance, progress, self.scheduler.swing_s_for(i), step_h)
            self.driver.set_angles(i, self.target_angles[i])

    # --------------------------- mpc / kinematic helpers ---------------------------
    def apply_mpc_corrections(self, offsets_lf: List[Vec3]) -> None:
        for leg, off in zip(self.legs, offsets_lf):
            leg.set_mpc_offset(off)

    def foot_positions_body(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].get_current_leg_pos()) for i in range(4)]

    def landing_targets_body(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].get_nominal_landing_pos()) for i in range(4)]

    # --------------------------- twist / step geometry ---------------------------
    def _active_gait(self) -> Gait:
        """Gait whose stance time / reach define the step geometry (STAND -> the one we'd start)."""
        g = self.scheduler.gait
        return self.moving_gait if g.is_stand else g

    def _stopping(self) -> bool:
        p = self.scheduler.pending
        return (not self.scheduler.gait.is_stand) and p is not None and p.is_stand

    def _limit(self, v: float, w: float, gait: Gait):
        """Scale (v, w) together (keeps R = v/w) so no foot exceeds the gait's reach / coxa reach."""
        T = gait.stance_s
        span = 2.0 * gait.max_reach_mm          # full foot excursion over one stance
        k = 1.0
        for p in self._nom_bf:
            sx = abs(v - w * p.y) * T
            sy = abs(w * p.x) * T
            k = min(k, span / sx if sx > 1e-9 else 1.0,
                    self.max_step_y_mm / sy if sy > 1e-9 else 1.0)
        return v * k, w * k

    def _update_twist(self, dt_s: float) -> None:
        g = self._active_gait()

        if self.scheduler.gait.is_stand:
            self._v = self._w = 0.0                            # nothing sweeps
            self._geom = self._limit(*self._cmd, g)            # so the first swing lands correctly
        elif self._stopping():
            pass                                               # hold last twist until the cycle ends
        else:
            vc, wc = self._limit(*self._cmd, g)
            self._geom = (vc, wc)
            self._v += max(-self.a_v_mm_s2 * dt_s, min(self.a_v_mm_s2 * dt_s, vc - self._v))
            self._w += max(-self.a_w_rad_s2 * dt_s, min(self.a_w_rad_s2 * dt_s, wc - self._w))

        vg, wg = self._geom
        T = g.stance_s
        for leg, p in zip(self.legs, self._nom_bf):
            vel = Vec3(-(self._v - self._w * p.y), -(self._w * p.x), 0.0)
            step = Vec3((vg - wg * p.y) * T, (wg * p.x) * T, 0.0)
            leg.set_stance(vel, step)

    # ------------------------------------------------------------------
    @property
    def period_s(self):    return self.scheduler.gait.period_s
    @property
    def t_stance_s(self):  return self._active_gait().stance_s
    @property
    def v_max_mm_s(self):  return 2.0 * self._active_gait().max_reach_mm / self._active_gait().stance_s