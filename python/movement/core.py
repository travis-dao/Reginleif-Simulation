import warnings
from typing import List, Optional
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from .leg_controller import LegController
from .mpc import MPC, MPCProblem, MPCResult, State, NX, NUM_LEGS, rot_z
from .state_estimator import StateEstimator, EstimatorConfig, ImuData, rot_from_rpy
from .contact_scheduler import ContactScheduler
from .swing import SwingPlanner, SwingConfig
from .stance import StancePlanner, StanceConfig

MM = 1e-3
def _v_m(v) -> np.ndarray: return np.array([v.x, v.y, v.z]) * MM
def _wrap(a: float) -> float: return (a + np.pi) % (2 * np.pi) - np.pi

class Mode(Enum):
    STAND = auto()
    LEAD = auto()
    WALK = auto()
    TAIL = auto()


class Core:
    """Holds x/y/yaw/height/roll/pitch with the MPC; the ContactScheduler decides which feet are
    in stance (that mask goes into the MPC and the estimator) and the SwingPlanner moves the
    swing feet. Stance feet are never commanded by the swing code."""

    def __init__(
        self,
        mpc: MPC,
        leg_ctrl: LegController,
        z_des_m: float,
        z_neutral_m: Optional[float] = None,   # height the neutral foot pose corresponds to
        solve_period_s: float = 0.03,
        ramp_s: float = 1.0,
        gravity_z_mps2: float = -9.81,
        z_rate_mps: float = 0.2,              # height command slew rate
        z_range_m: tuple = (0.10, 0.30),       # set to the reachable range of your legs
        att_rate_rps: float = 0.2,             # roll/pitch command slew rate
        att_limit_rad: float = 0.5,           # roll/pitch command clamp
        scheduler: Optional[ContactScheduler] = None,
        swing_cfg: Optional[SwingConfig] = None,
        stance_cfg: Optional[StanceConfig] = None,
    ):
        self.mpc = mpc
        self.lc = leg_ctrl
        self.period = solve_period_s
        self.ramp_s = ramp_s
        self._t_engaged = 0.0
        self._t_since = 1e9

        self.z_range = z_range_m
        self.z_rate = z_rate_mps
        self.z_cmd = z_des_m                   # commanded height
        self.z_ref = z_des_m                   # slewed height actually used
        self.lc.z_neutral_m = z_neutral_m if z_neutral_m is not None else z_des_m
        self.lc.set_height(self.z_ref)

        self.att_rate = att_rate_rps
        self.att_limit = att_limit_rad
        self.roll_cmd = self.pitch_cmd = 0.0
        self.roll_ref = 0.0
        self.pitch_ref = 0.2
        self.lc.set_attitude(0.0, 0.0)

        self.yaw_des: Optional[float] = None   # latched on the first solve
        self._hold_xy: Optional[np.ndarray] = None

        self.sched = scheduler or ContactScheduler("stand")
        self.swing = SwingPlanner(swing_cfg)
        self.stance = StancePlanner(stance_cfg)     # push-back / CoM advance of the stance legs

        self.last_result: Optional[MPCResult] = None
        self._f_world = np.zeros((NUM_LEGS, 3))
        self.lc.mass_kg = mpc.cfg.mass

        self.estimator = StateEstimator(EstimatorConfig(
            foot_rel_body_fn=self._foot_rel_body_m,
            stance_fn=self.lc.stance_flags,
            gravity_z=gravity_z_mps2,
        ))
        self.state: State = self.estimator.state
        self.mode = Mode.STAND

        # single-step sequence (the MPC reference moves the body forward while the leg steps)
        # idle -> lead (announced to the scheduler/MPC, all four feet still down)
        #      -> swing (scheduler liftoff) -> tail (after touchdown) -> idle
        self._seq = "idle"
        self._seq_t = 0.0
        self._seq_leg = 0
        self._base_xy: Optional[np.ndarray] = None   # hold xy without any step displacement
        self._lead_s = 0.1
        self._step_T_st: Optional[float] = None      # Raibert stance time of the current step
        self._swing_time = 0.3
        self._extra_step = np.zeros((NUM_LEGS, 2))   # step offset (heading frame) of the stepping leg
        # legs whose landing target is already planned (announced or swinging); cleared at touchdown
        self._planned = np.zeros(NUM_LEGS, dtype=bool)

    # ------------------------------------------------------------------
    def set_height(self, z_m: float) -> None:
        self.z_cmd = float(np.clip(z_m, *self.z_range))

    def set_attitude(self, roll_rad: float, pitch_rad: float) -> None:
        self.roll_cmd = float(np.clip(roll_rad, -self.att_limit, self.att_limit))
        self.pitch_cmd = float(np.clip(pitch_rad, -self.att_limit, self.att_limit))

    def set_gait(self, name: str) -> None:
        self.sched.set_gait(name)

    def step_once(self, leg: int = 0, vel_xy_mps=(0.1, 0.0), step_xy_m=None,
                  swing_time_s: float = 0.3, lead_s: float = 0.2, tail_s: float = 0.1,
                  stance_time_s: Optional[float] = None) -> bool:
        """Take ONE step with `leg` (0..3 = FL FR BR BL), no weight pre-shift.

        The body is driven at the COMMAND VELOCITY vel_xy_mps (heading frame): the MPC reference
        velocity ramps 0 -> v over lead_s, holds v during the swing and ramps back to 0 over tail_s,
        so the stance feet push back exactly as they would in a walk (StancePlanner). The net body
        advance is v * (lead/2 + swing + tail/2).

        The step is announced to the scheduler immediately: the leg stays in stance for lead_s,
        but the MPC contact horizon already shows it leaving (and landing at its planned target),
        so the MPC unloads it and loads the other three ahead of time. The swing foot lands at the
        Raibert target for that velocity (hip at touchdown + v * T_stance / 2); stance_time_s is the
        T_stance used there (default: the current gait's duty * period). step_xy_m optionally adds
        an extra heading-frame offset on top. Afterwards the body stays at the advanced position
        and every foot's nominal is consistent with where it stands.
        Returns False if busy / not on four feet."""
        if self._seq != "idle" or self.sched.gait.name != "stand" or not self.sched.stance.all():
            return False
        leg = int(leg)
        if not self.sched.step_once(leg, swing_time_s, delay_s=lead_s):
            return False

        horizon_s = self.mpc.N * self.mpc.cfg.dt
        if horizon_s < lead_s + swing_time_s:
            warnings.warn(f"MPC horizon {horizon_s:.2f}s < lead+swing {lead_s + swing_time_s:.2f}s: "
                          "the MPC will not see the landing")

        s0 = self.state
        if self._hold_xy is None:
            self._hold_xy = s0.pos[:2].copy()
        yaw = s0.yaw if self.yaw_des is None else self.yaw_des
        Rz2 = rot_z(yaw)[:2, :2]
        self._base_xy = self._hold_xy - self.stance.shift
        self._lead_s, self._swing_time = float(lead_s), float(swing_time_s)
        self._step_T_st = stance_time_s
        v_w = Rz2 @ np.asarray(vel_xy_mps, dtype=float)
        self.swing.vel_cmd = v_w.copy()               # Raibert foot placement follows the command
        self.stance.begin(v_w, lead_s, swing_time_s, tail_s)
        self._extra_step[:] = 0.0
        if step_xy_m is not None:
            self._extra_step[leg] = np.asarray(step_xy_m, dtype=float)
        self._seq_leg, self._seq, self._seq_t = leg, "lead", 0.0

        # plan the landing target now so the MPC horizon can use it during the lead
        T_st = stance_time_s if stance_time_s else self.sched.gait.duty * self.sched.gait.period_s
        self._plan_swing(leg, self._foot_world(s0), s0, self._swing_time, T_st, announce=True)

        self._t_since = 1e9                       # solve on the next tick: announce the step to the MPC
        return True

    @property
    def step_done(self) -> bool:
        return self._seq == "idle"

    def reset(self, p0: np.ndarray, v0: np.ndarray, imu: ImuData) -> None:
        self.estimator.reset(p0, v0, imu)

    def estimate(self, dt_s: float, imu: ImuData) -> State:
        """Call EVERY control tick, also before the MPC engages."""
        self.state = self.estimator.update(dt_s, imu)
        return self.state

    def _foot_rel_body_m(self) -> np.ndarray:
        return np.array([_v_m(p) for p in self.lc.foot_positions_body()])

    def _foot_world(self, s0: State) -> np.ndarray:
        """Measured foot positions, world frame (4, 3) [m]."""
        R = rot_from_rpy(np.array([s0.roll, s0.pitch, s0.yaw]))
        return np.array([s0.pos + R @ _v_m(p) for p in self.lc.foot_positions_body()])

    def stance_anchor_drift(self) -> float:
        """[m] how far any stance foot has moved from where it touched down (log this)."""
        return self.swing.anchor_drift(self._foot_world(self.state), self.sched.stance)

    # ------------------------------------------------------------------
    def update(self, dt_s: float) -> Optional[MPCResult]:
        """MPC tick; solves from the latest estimate() every solve_period, and immediately on any
        contact change (liftoff / touchdown) or step announcement."""
        self._t_since += dt_s
        self._t_engaged += dt_s

        # contact state + swing references every tick
        self.sched.update(dt_s)
        self.lc.set_contact(self.sched.stance)
        self._update_sequence(dt_s)
        self._update_swing()

        self._update_orientation(dt_s)

        contact_changed = bool(self.sched.liftoff.any() or self.sched.touchdown.any())
        if self._t_since < self.period and not contact_changed:
            return self.last_result
        self._t_since = 0.0

        s0 = self.state
        if self.yaw_des is None:
            self.yaw_des = s0.yaw
        if self._hold_xy is None:
            self._hold_xy = s0.pos[:2].copy()
        self.yaw_des = s0.yaw + _wrap(self.yaw_des - s0.yaw)

        x_ref = self._reference(s0)
        contact = self.sched.contact_horizon(self.mpc.N, self.mpc.cfg.dt)
        feet = self._foot_rel_pos(s0, x_ref, contact)

        res = self.mpc.solve(MPCProblem(x0=s0, x_ref=x_ref, foot_rel_pos=feet, contact=contact))
        self.last_result = res
        if res.success:                       # on failure keep the last good forces
            self._f_world = res.u0.foot_ground_force.copy()
        ramp = min(1.0, self._t_engaged / self.ramp_s) if self.ramp_s > 0 else 1.0
        self.lc.set_mpc_forces(self._f_world, ramp)
        return res

    def _update_orientation(self, dt_s: float):
        # slew the height every tick so the legs and the MPC see the same smooth reference
        self.z_ref += float(np.clip(self.z_cmd - self.z_ref, -self.z_rate * dt_s, self.z_rate * dt_s))
        self.lc.set_height(self.z_ref)
        da = self.att_rate * dt_s
        self.roll_ref += float(np.clip(self.roll_cmd - self.roll_ref, -da, da))
        self.pitch_ref += float(np.clip(self.pitch_cmd - self.pitch_ref, -da, da))
        self.lc.set_attitude(self.roll_ref, self.pitch_ref)

    # ------------------------------------------------------------------
    def _plan_swing(self, i: int, foot_w: np.ndarray, s0: State, T_sw: float, T_st: float,
                    announce: bool = False) -> None:
        """Plan leg i's swing (start, Raibert target, ground z). With announce=True the leg is
        still in stance: only the target is stored (swing stays inactive, anchor kept) so the MPC
        can see the landing; the real plan is redone at liftoff."""
        yaw = s0.yaw if self.yaw_des is None else self.yaw_des
        Rz2 = rot_z(yaw)[:2, :2]
        # hip at touchdown: the un-shifted base position (step sequence) or the predicted CoM
        if self._base_xy is not None and self._seq != "idle":
            t_td = self._seq_t + T_sw + (self._lead_s if announce else 0.0)   # time of touchdown
            com_pred = self._base_xy + self.stance.profile(t_td)[0]
        else:
            com_pred = s0.pos[:2] + s0.linear_vel[:2] * T_sw
        others = [j for j in np.flatnonzero(self.sched.stance) if j != i]
        z_g = float(foot_w[others, 2].mean()) if others else float(foot_w[i, 2])
        hip_xy = com_pred + Rz2 @ (self.lc.nominal_foot_body_m(i)[:2] + self._extra_step[i])

        if announce:
            anchor = self.swing.anchor[i].copy()
            self.swing.begin(i, foot_w[i], hip_xy, s0.linear_vel[:2], z_g, T_sw, T_st)
            self.swing.active[i] = False
            self.swing.anchor[i] = anchor
        else:
            self.swing.begin(i, foot_w[i], hip_xy, s0.linear_vel[:2], z_g, T_sw, T_st)
        self._planned[i] = True

    def _update_swing(self) -> None:
        sch, s0 = self.sched, self.state
        foot_w = self._foot_world(s0)

        for i in np.flatnonzero(sch.touchdown):          # latch the new anchor
            self.swing.end(i, foot_w[i])
            self._planned[i] = False
        self.swing.latch_missing(foot_w, sch.stance)

        if sch.liftoff.any():                            # (re)plan the swing once, at liftoff
            g = sch.gait
            T_sw, T_st = sch.swing_time_s, g.duty * g.period_s
            if self._seq != "idle" and self._step_T_st:
                T_st = self._step_T_st
            for i in np.flatnonzero(sch.liftoff):
                self._plan_swing(int(i), foot_w, s0, T_sw, T_st)

        p_ref, v_ref = foot_w.copy(), np.zeros((NUM_LEGS, 3))
        prog = sch.swing_progress()
        for i in np.flatnonzero(~sch.stance):
            if self.swing.active[i]:
                p_ref[i], v_ref[i] = self.swing.sample(i, prog[i])
        self.lc.set_swing_refs(p_ref, v_ref)             # only used for legs that are in swing

    def _update_sequence(self, dt: float) -> None:
        if self._seq == "idle":
            return
        self._seq_t += dt
        self.stance.update(dt)                           # CoM advance: stance feet push back
        if self._seq == "lead":
            if self.sched.liftoff[self._seq_leg]:        # scheduler releases the foot after lead_s
                self._seq = "swing"
        elif self._seq == "swing":
            if self.sched.touchdown[self._seq_leg]:      # planted: its new nominal is where it landed
                i = self._seq_leg
                yaw = self.state.yaw if self.yaw_des is None else self.yaw_des
                new_nom = rot_z(yaw)[:2, :2].T @ (self.swing.target[i, :2] - self._base_xy)
                self.lc.nom_offset_xy[i] += new_nom - self.lc.nominal_foot_body_m(i)[:2]
                self._extra_step[i] = 0.0
                self._seq = "tail"
        elif self._seq == "tail":
            if self.stance.done:
                self.stance.finish()
                self.swing.vel_cmd = np.zeros(2)
                self._seq = "idle"
        self._hold_xy = self._base_xy + self.stance.shift
        self.lc.set_com_shift(self.stance.shift)         # stance nominals follow the moving body
        self.lc.set_stance_push(self.stance.push_forces(self.sched.stance, self.mpc.cfg.mass))

    def _reference(self, s0: State) -> List[np.ndarray]:
        out = []
        for k in range(self.mpc.N):
            x = np.zeros(NX)
            x[0] = self.roll_ref
            x[1] = self.pitch_ref
            x[2] = self.yaw_des
            x[3:5] = self._hold_xy
            x[5] = self.z_ref
            x[12] = s0.g
            if self._seq != "idle":                  # moving CoM reference: position + velocity
                pos, vel, _ = self.stance.profile(self._seq_t + (k + 1) * self.mpc.cfg.dt)
                x[3:5] = self._base_xy + pos
                x[9:11] = vel
            out.append(x)
        return out

    def _foot_rel_pos(self, s0: State, x_ref: List[np.ndarray], contact: List[List[bool]]) -> List[np.ndarray]:
        """Stance feet: measured world position (true lever arms). A planned foot that is (or will
        be) in the air at some earlier horizon step and is in stance again at step k lands at its
        planned swing target. This also covers the lead phase, when the foot is still down."""
        world = self._foot_world(s0)
        out = []
        left_ground = [False] * NUM_LEGS
        for k in range(self.mpc.N):
            com = s0.pos if k == 0 else x_ref[k - 1][3:6]
            rel = world - com
            for i in range(NUM_LEGS):
                if not contact[k][i]:
                    left_ground[i] = True
                elif left_ground[i] and self._planned[i]:
                    rel[i] = self.swing.target[i] - com
            out.append(rel)
        return out