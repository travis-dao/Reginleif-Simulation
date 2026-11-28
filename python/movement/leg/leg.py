import math
from dataclasses import dataclass
from enum import Enum, auto

from .leg_config import (BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM, Offset, Theta3, Vec3)
from .movement import EPSILON, IK
from .gait import Gait, STAND
from .limits import ServoConfig

G_MPS2 = 9.81

class LegState(Enum):
    NEUTRAL = auto()
    SWING = auto()
    STANCE = auto()

@dataclass
class LegContext:
    """body-motino info shared by all legs. vel in mm/s, body-yaw frame"""
    vx: float = 0.0;        vy: float = 0.0;        wz: float = 0.0         # measured (filtered)
    cmd_vx: float = 0.0;    cmd_vy: float = 0.0;    cmd_wz: float = 0.0     # commanded
    plan_vx: float = 0.0;   plan_vy: float = 0.0;   plan_wz: float = 0.0    # ramped commanded (stance sweep)
    height_m: float = 0.25


@dataclass
class FootPositionState:
    curr: Vec3
    target: Vec3
    swing_start: Vec3


def clamp_to_limits(angles_deg: Theta3, leg_idx: int) -> Theta3:
    lim = ServoConfig.limits[leg_idx]
    return Theta3(
        lim.coxa.clamp(angles_deg.coxa),
        lim.femur.clamp(angles_deg.femur),
        lim.tibia.clamp(angles_deg.tibia),
    )
def _is_right_leg(leg_id: int) -> bool: return leg_id == 1 or leg_id == 2


class Leg:
    MPC_OFFSET_TAU_S = 0.01     # low-pass time constant of the MPC foot offset
    Z_SETTLE_MM_S = 100.0       # after touchdown, ease z back to ground plane

    def __init__(self, leg_id: int):
        neutral = Offset.neutral_foot_pos_lf[leg_id]

        self.id = leg_id

        self.foot_state = FootPositionState(curr=neutral.copy(), target=neutral.copy(), swing_start=neutral.copy())
        self.leg_state = LegState.NEUTRAL
        self.progress = 0.0
        self._p0 = 0.0
        self.servo_angles_deg = Theta3()

        self.mpc_offset_lf = Vec3(0.0, 0.0, 0.0)
        self._mpc_offset_cmd = Vec3(0.0, 0.0, 0.0)

        self._gait: Gait = STAND
        self.swing_v0 = Vec3(0.0, 0.0, 0.0)
        self.land_pos = neutral.copy() # raibert touchdown point (lf), refreshed every tick

        self._move_leg()
        print(f"leg {self.id} | {self.servo_angles_deg}")

    # -------------------------- update --------------------------
    def update(self, dt_s: float, stance: bool, progress: float, swing_s: float, gait: Gait, ctx: LegContext) -> Theta3:
        """Everything is driven by the scheduler's (stance, progress); the leg integrates nothing itself except the stance sweep."""
        self._gait = gait
        self.progress = progress
        self.land_pos = self._raibert(ctx, gait)

        if stance:
            if self.leg_state != LegState.STANCE:
                self.leg_state = LegState.STANCE # touchdown
            self._update_stance(dt_s, ctx)
        else:
            if self.leg_state != LegState.SWING:
                self._begin_swing(progress, ctx)
            self._update_swing(progress, swing_s, ctx)

        # low-pass the MPC offset; swing legs carry no ground force -> decay to 0
        zero = Vec3(0.0, 0.0, 0.0)
        cmd = zero if not stance else self._mpc_offset_cmd
        alpha = 1.0 - math.exp(-dt_s / self.MPC_OFFSET_TAU_S)
        self.mpc_offset_lf = self.mpc_offset_lf + (cmd - self.mpc_offset_lf) * alpha

        # nominal gait position: never modified by PID or MPC
        p_ik = self.foot_state.target.copy()
        # self.mpc_offset_lf.y = 0
        self.foot_state.curr = p_ik + self.mpc_offset_lf

        self._move_leg()
        return self.servo_angles_deg
    
    # -------------------------- setters / queries --------------------------
    def set_mpc_offset(self, offset_lf: Vec3) -> None:
        self._mpc_offset_cmd = offset_lf.copy()

    def grounded(self) -> bool: return self.leg_state != LegState.SWING
    def cur_pos(self) -> Vec3: return self.foot_state.curr
    def nom_land_pos(self) -> Vec3: return self.land_pos.copy()

    def stance_vel(self, ctx: LegContext) -> Vec3:
        """Foot velocity in the body frame for a world-fixed foot: -(v + w x r), using the planned speed."""
        p, b = self.foot_state.target, Offset.leg_base_pos_bf[self.id]
        rx, ry = b.x + p.x, b.y + p.y
        return Vec3(-(ctx.plan_vx - ctx.plan_wz * ry), -(ctx.plan_vy + ctx.plan_wz * rx), 0.0)

    # -------------------------- foot placement --------------------------
    def _raibert(self, ctx: LegContext, gait: Gait) -> Vec3:
        """p_land = p_hip + v*t_stance/2 + k*(v - v_cmd),  k = sqrt(h/g)   (yaw enters via w x r)."""
        n, b = Offset.neutral_foot_pos_lf[self.id], Offset.leg_base_pos_bf[self.id]
        rx, ry = b.x + n.x, b.y + n.y
        k = math.sqrt(max(ctx.height_m, 1e-3) / G_MPS2)
        vx, vy = ctx.vx     - ctx.wz     * ry, ctx.vy     + ctx.wz     * rx # hip vel, measured
        cx, cy = ctx.cmd_vx - ctx.cmd_wz * ry, ctx.cmd_vy + ctx.cmd_wz * rx # hip vel, commanded
        half = 0.5 * gait.stance_s
        dx, dy = half * vx + k * (vx - cx), half * vy + k * (vy - cy)
        d = math.hypot(dx, dy)
        if d > gait.max_reach_mm:
            dx, dy = dx * gait.max_reach_mm / d, dy * gait.max_reach_mm / d
        return Vec3(n.x + dx, n.y, n.z)

    # -------------------------- internals --------------------------
    def _begin_swing(self, progress: float, ctx: LegContext) -> None:
        self.swing_v0 = self.stance_vel(ctx)
        self.foot_state.swing_start = self.foot_state.target.copy()
        self._p0 = progress # >0 if a gait switch dropped usin mid-swing
        self.leg_state = LegState.SWING

    def _update_stance(self, dt_s: float, ctx: LegContext) -> None:
        foot, n = self.foot_state.target, Offset.neutral_foot_pos_lf[self.id]
        v = self.stance_vel(ctx)
        foot.x += v.x * dt_s
        foot.y += v.y * dt_s
        ex, ey = foot.x - n.x, foot.y - n.y # stay inside the reachable patch

        d, r = math.hypot(ex, ey), self._gait.max_reach_mm
        if d > r:
            foot.x, foot.y = n.x + ex * r / d, n.y + ey * r / d
        dz = n.z - foot.z
        step = self.Z_SETTLE_MM_S * dt_s
        foot.z += max(-step, min(step, dz))

    def _update_swing(self, progress: float, swing_s: float, ctx: LegContext) -> None:
        p0 = self._p0
        t = 1.0 if p0 >= 0.999 else min(max((progress - p0) / (1.0 - p0), 0.0), 1.0)
        T = max(swing_s * (1.0 - p0), EPSILON)
        start, target, foot = self.foot_state.swing_start, self.land_pos, self.foot_state.target

        cap = 0.6 * math.hypot(target.x - start.x, target.y - start.y) # mm
        def lim(v):
            m = math.hypot(v.x, v.y) * T
            return v * (cap / m) if m > cap else v
        v0 = lim(self.swing_v0 * 0.7)
        v1 = lim(self.stance_vel(ctx)) # arrive moving like a planted foot (soft touchdown)

        h00 =  2*t**3 - 3*t**2 + 1; h10 = t**3 - 2*t**2 + t
        h01 = -2*t**3 + 3*t**2;     h11 = t**3 - t**2
        foot.x = h00*start.x + h10*T*v0.x + h01*target.x + h11*T*v1.x
        foot.y = h00*start.y + h10*T*v0.y + h01*target.y + h11*T*v1.y
        u = t ** 0.7
        foot.z = start.z + self._gait.step_height_mm * math.sin(math.pi * u) ** 2
    
    def _move_leg(self) -> None:
        target = self.foot_state.curr.copy()
        target.y *= -1.0 if _is_right_leg(self.id) else 1.0
        angles = IK.solve(target, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM)
        if angles is not None:
            if not _is_right_leg(self.id):
                angles = IK.invert_angles(angles)
        else:
            print(f"Leg {self.id} IK failed")
            return
        self.servo_angles_deg = angles