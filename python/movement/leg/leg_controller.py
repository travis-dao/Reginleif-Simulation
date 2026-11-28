import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))

from typing import List, Optional
import math

from .leg import Leg, LegContext
from .leg_config import Offset, Theta3, Vec3
from .gait import Gait, GaitScheduler, STAND, WALK
from .movement import LegDriver
from motion.mpc import State

NUM_SERVOS = 12


def leg_to_body_frame(leg: int, foot_pos_lf: Vec3) -> Vec3: return Offset.leg_base_pos_bf[leg] + foot_pos_lf
def body_to_leg_frame(leg: int, foot_pos_bf: Vec3) -> Vec3: return foot_pos_bf - Offset.leg_base_pos_bf[leg]

def _toward(x: float, target: float, max_step: float) -> float:
    return x + max(-max_step, min(max_step, target - x))

class LegController:
    V_FILT_TAU_S = 0.05
    PLAN_ACCEL_MM_S2 = 1500.0 # how fast the stance-sweep speed follows the command
    PLAN_ALPHA_RAD_S2 = 6.0

    def __init__(self, model, data, walk_gait: Gait = WALK):
        self.legs: List[Leg] = [Leg(i) for i in range(4)]
        self.driver: LegDriver = LegDriver(model, data, debug=False)
        self.target_angles: List[Theta3] = [Theta3() for _ in range(4)]

        self.scheduler = GaitScheduler(STAND)
        self.walk_gait = walk_gait # gait used while moving (swap at runtime)
        self.body_height_m = 0.25

        self._state = State()
        self.ctx = LegContext()
        self._vx_f = self._vy_f = 0.0
        self._cmd = (0.0, 0.0) # (v mm/s along x, wz rad/s)

    # -------------------------- update --------------------------
    def update(self, dt_s: float, state: State | None):
        if state is not None:
            self._state = state
            self._update_context(state, dt_s)
        self._ramp_plan(dt_s)
        self.scheduler.advance(dt_s)

        gait = self.scheduler.gait
        for i, leg in enumerate(self.legs):
            stance, prog = self.scheduler.leg_phase(i)
            self.target_angles[i] = leg.update(dt_s, stance, prog, self.scheduler.swing_s_for(i), gait, self.ctx)
            self.driver.set_angles(i, self.target_angles[i])

    def _update_context(self, s: State, dt_s: float) -> None:
        cos, sin = math.cos(s.yaw), math.sin(s.yaw)
        vx = ( cos * s.linear_vel[0] + sin * s.linear_vel[1]) * 1e3     # world -> body-yaw frame, mm/s
        vy = (-sin * s.linear_vel[0] + cos * s.linear_vel[1]) * 1e3
        a = 1.0 - math.exp(-dt_s / self.V_FILT_TAU_S)
        self._vx_f += (vx - self._vx_f) * a
        self._vy_f += (vy - self._vy_f) * a
        cx = self.ctx
        cx.vx, cx.vy, cx.wz = self._vx_f, self._vy_f, float(s.angular_vel[2])
        cx.height_m = self.body_height_m

    def _ramp_plan(self, dt_s: float) -> None:
        cx = self.ctx
        cx.cmd_vx, cx.cmd_wz = self._cmd
        if self.scheduler.gait.is_stand:
            cx.plan_vx = cx.plan_vy = cx.plan_wz = 0.0
            return
        cx.plan_vx = _toward(cx.plan_vx, cx.cmd_vx, self.PLAN_ACCEL_MM_S2 * dt_s)
        cx.plan_wz = _toward(cx.plan_wz, cx.cmd_wz, self.PLAN_ALPHA_RAD_S2 * dt_s)

    # -------------------------- commands --------------------------
    def set_body_command(self, v_mm_s: float, wz_rad_s: float = 0.0) -> None:
        self._cmd = (v_mm_s, wz_rad_s)

    def set_walk_gait(self, gait: Gait) -> None:
        self.walk_gait = gait
        if not self.scheduler.gait.is_stand:
            self.scheduler.request(gait) # applied at the next cycle boundary

    def request_start(self) -> None: self.scheduler.request(self.walk_gait)
    def request_stop(self) -> None: self.scheduler.request(STAND)

    def apply_mpc_corrections(self, offset_lf: List[Vec3]) -> None:
        for leg, off in zip(self.legs, offset_lf): leg.set_mpc_offset(off)

    # -------------------------- queries --------------------------
    @property
    def gait(self) -> Gait: return self.scheduler.gait
    def grounded(self) -> bool: return all(leg.grounded() for leg in self.legs)
    def idle(self) -> bool: return self.scheduler.settled() and self.grounded()
    def swing_legs(self): return [i for i, leg in enumerate(self.legs) if not leg.grounded()]
    def contact_at(self, t: float) -> List[bool]: return self.scheduler.contact_at(t)

    def foot_positions_body(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].cur_pos()) for i in range(4)]
    def foot_positions_body_nominal(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].foot_state.target) for i in range(4)]
    def landing_targets_body(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].nom_land_pos()) for i in range(4)]

    @property
    def period_s(self): return self.scheduler.gait.period_s
    @property
    def duty(self): return self.scheduler.gait.duty
    @property
    def swing_s(self): return self.scheduler.gait.swing_s