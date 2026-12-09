from typing import List, Optional, Tuple
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .leg_controller import LegController
from .mpc import MPC, MPCResult, State, NUM_LEGS
from .mpc_problem import build_problem, landing_steps
from .mpc_runner import MPCRunner
from .state_estimator import StateEstimator, EstimatorConfig, ImuData
from .contact_scheduler import ContactScheduler
from .planners import SwingPlanner, StancePlanner
from .com_reference import CoMReference
from .touchdown import TouchdownMonitor
from .swing_coordinator import SwingCoordinator, FootContext
from .command import BodyCommand

from .util.frame import rot_from_rpy, foot_pos_world
from .util.math import wrap
from .util.const import EPSILON
from .sensors.contact import FootContactDetector


class Mode(IntEnum):
    STAND = 0
    PUSH = 1
    WALK = 2
    TAIL = 3

@dataclass(frozen=True)
class Tick:
    """Everything that is fixed for the duration of one update()"""
    dt: float
    s0: State
    foot_w: np.ndarray      # (4, 3) measured foot positions, world

class Core:
    def __init__(
        self,
        mpc: MPC,
        leg_controller: LegController,
        solve_period_s: float = 0.03,
        ramp_s: float = 1.0,
        push_s: float = 0.3,                  # STAND -> WALK ramp duration
        walk_acc_mps2: float = 0.5,           # CoM reference acceleration limit while walking
        vel_limit_mps: float = 0.3,           # clamp on the commanded speed
        walk_gait: str = "walk",
        period_range_s: Tuple[float, float] = (0.8, 5.0),   # gait period limits (fast, slow)
        ref_max_lag_m: float = 0.04,          # WALK: the CoM reference may lead the measured CoM by at most this
        contact_detector: Optional[FootContactDetector] = None,   # if given, call core.sense(data) every tick
    ):
        self.mpc = mpc
        self.lc = leg_controller
        self.cmd = self.lc.cmd                 # LegCommand: written here, read by the LegController (shared object)
        self.mpc_runner = MPCRunner(mpc, solve_period_s)
        self.ramp_s = ramp_s
        self._t_engaged = 0.0
        self._engaged = False

        self.body = BodyCommand()

        self.yaw_des: float = 0.0

        self.scheduler = ContactScheduler()
        self.swing = SwingPlanner()
        self.com = CoMReference(
            StancePlanner(omega=5.0 / push_s, a_max=2.0, v_max=vel_limit_mps),
            walk_accel_mps2=walk_acc_mps2,
            max_lag_m=ref_max_lag_m,
        )
        self.touchdown = TouchdownMonitor(detector=contact_detector)

        self.lc.mass_kg = mpc.cfg.mass

        self.estimator = StateEstimator(EstimatorConfig(
            foot_rel_body_fn=self.lc.foot_pos_body_m,
            stance_fn=self.lc.stance_flags
        ))
        self.state: State = self.estimator.state
        self.mode = Mode.STAND

        # walking
        self.vel_cmd = np.zeros(2)                   # commanded velocity, heading frame [m/s]
        self.vel_limit = float(vel_limit_mps)
        self._push_s = float(push_s)
        self._walk_gait = walk_gait
        self._period_range = (float(period_range_s[0]), float(period_range_s[1]))

        self.feet = SwingCoordinator(
            scheduler=self.scheduler, swing=self.swing, touchdown=self.touchdown, lc=self.lc,
            walk_gait=walk_gait, mpc_dt=mpc.cfg.dt,
        )

    @property
    def swing_err(self) -> np.ndarray:             # log: |swing ref - foot| per leg, kept for existing callers
        return self.feet.swing_err

    # ------------------------------------------------------------------ sensing
    def sense(self, data) -> None:
        """core.sense(data); core.update(dt)"""
        self.touchdown.sense(data)

    def set_measured_contact(self, contact, normal_force=None) -> None:
        self.touchdown.feed(contact, normal_force)

    # ------------------------------------------------------------------ commands
    def set_height(self, z_m: float) -> None:
        self.body.set_height(z_m)

    def set_attitude(self, roll_rad: float, pitch_rad: float) -> None:
        self.body.set_attitude(roll_rad, pitch_rad)

    def set_velocity(self, vel_xy_mps) -> None:
        """Command a body velocity (heading frame: x forward, y left) in m/s.
        Nonzero from STAND starts PUSH -> WALK (once the MPC force ramp has finished);
        zero while walking stops the gait and returns to STAND. Speed is clamped to vel_limit"""
        v = np.asarray(vel_xy_mps, dtype=float).reshape(2).copy()
        n = float(np.linalg.norm(v))
        if n > self.vel_limit:
            v *= self.vel_limit / n
        self.vel_cmd = v

    @property
    def moving(self) -> bool:
        return not self.touchdown.fault and float(np.linalg.norm(self.vel_cmd)) > EPSILON

    @property
    def _holding(self) -> bool:
        """The scheduler is parked this tick (some leg awaits contact)"""
        return bool(self.scheduler.awaiting.any())

    # ------------------------------------------------------------------ estimation / kinematics
    def reset(self, p0: np.ndarray, v0: np.ndarray, imu: ImuData) -> None:
        self.estimator.reset(p0, v0, imu)
        self.state = self.estimator.state      # in case reset replaced the object
        self.engage()

    def latch_height(self) -> float:
        """Call once the robot has settled: take the standing height from the measured feet"""
        foot_w = foot_pos_world(self.state, self.lc.foot_pos_body_m())
        z = float(self.state.pos[2] - foot_w[:, 2].mean())
        self.body.latch_height(z)
        self.lc.z_neutral_m = z
        return z

    def engage(self) -> None:
        self.yaw_des = self.state.yaw
        self.com.engage(self.state.pos[:2])
        self._t_engaged = 0.0
        self.mpc_runner.reset()
        self._engaged = True

    def estimate(self, dt_s: float, imu: ImuData) -> State:
        self.state = self.estimator.update(dt_s, imu)
        return self.state
    
    def _heading_yaw(self) -> float:
        return self.yaw_des

    def _heading_rot2(self) -> np.ndarray:
        """2x2 rotation heading frame -> world"""
        return rot_from_rpy(np.array([0.0, 0.0, self._heading_yaw()]))[:2, :2]

    # ------------------------------------------------------------------ tick
    def _begin_tick(self, dt_s: float) -> Tick:
        if not self._engaged:
            raise RuntimeError("Core.update() called before reset()/engage()")
        self._t_engaged += dt_s
        self.mpc_runner.advance(dt_s)
        s0 = self.state
        self.yaw_des = s0.yaw + wrap(self.yaw_des - s0.yaw)    # same 2*pi branch as the measured yaw
        return Tick(dt_s, s0, foot_pos_world(s0, self.lc.foot_pos_body_m()))

    def update(self, dt_s: float) -> Optional[MPCResult]:
        tick = self._begin_tick(dt_s)

        self._update_mode(tick)
        self._update_foot_placement_cmd()
        landing_ok = self.touchdown.track(tick.dt)
        self.scheduler.update(tick.dt, landing_ok=landing_ok)
        swing_p, swing_v = self.feet.update(tick, self._foot_ctx(tick))
        self.body.update(tick.dt)
        res = self._step_solve(tick)
        self._publish(swing_p, swing_v)
        return res

    def _publish(self, swing_p_w: np.ndarray, swing_v_w: np.ndarray) -> None:
        """The only place Core writes to the LegCommand"""
        cmd = self.cmd
        cmd.stance = self.scheduler.stance.copy()
        cmd.z_des_m = self.body.z_ref
        cmd.roll_des, cmd.pitch_des = self.body.roll_ref, self.body.pitch_ref
        cmd.swing_p_w, cmd.swing_v_w = swing_p_w, swing_v_w
        cmd.com_shift_w = self.com.push_shift
        cmd.walk_ref = (self.com.ref_xy.copy(), self.com.v_ref.copy(), self.feet.anchor_w.copy()) if self.mode == Mode.WALK else None
        cmd.f_world = self.mpc_runner.f_world.copy()
        cmd.force_ramp = self._force_ramp()
    
    def _force_ramp(self) -> float:
        return min(1.0, self._t_engaged / self.ramp_s) if self.ramp_s > 0 else 1.0

    def _step_solve(self, tick: Tick) -> Optional[MPCResult]:
        contact_changed = bool(self.scheduler.liftoff.any() or self.scheduler.touchdown.any())
        if not self.mpc_runner.due(contact_changed):
            return self.mpc_runner.last_result

        contact = self._contact_horizon()
        landing = landing_steps(contact)
        plan = self.feet.announce_targets(tick, self._foot_ctx(tick), landing)
        problem = build_problem(
            self.mpc.N, self.mpc.cfg.dt, tick.s0, tick.foot_w, self.body, self.yaw_des, self._com_at,
            contact, landing, plan.planned, plan.target,
        )
        return self.mpc_runner.solve(problem)

    # ------------------------------------------------------------------ mode machine
    def _v_goal_w(self) -> np.ndarray:
        """Commanded velocity in the world frame (zero when stopped)"""
        if not self.moving:
            return np.zeros(2)
        return self._heading_rot2() @ self.vel_cmd

    def _update_mode(self, tick: Tick) -> None:
        v_goal = self._v_goal_w()

        if self.mode == Mode.STAND:
            scheduler = self.scheduler
            ready = self._t_engaged >= self.ramp_s and scheduler.is_standing and not scheduler.is_stopping and scheduler.stance.all()
            if self.moving and ready:
                self._begin_push(v_goal)
        
        elif self.mode == Mode.PUSH:
            self.com.update_push(tick.dt, v_goal)
            if self.scheduler.start_in_s <= tick.dt:
                self._end_push(tick)
        
        elif self.mode == Mode.WALK:
            self.com.step_walk(tick.dt, v_goal, self._holding, tick.s0.pos[:2])
            self._update_gait_command()
            self._maybe_return_to_stand()

    def _update_foot_placement_cmd(self) -> None:
        """Foot placement follows the command while a walk is on (or about to start)"""
        walking = self.mode in (Mode.PUSH, Mode.WALK)
        self.swing.vel_cmd = self._v_goal_w() if walking else np.zeros(2)
        
    def _update_gait_command(self) -> None:
        """Gait speed follows the command (latched at phase wrap); a zero command stops the gait"""
        scheduler = self.scheduler
        if self.moving:
            scheduler.set_period(self._gait_period())
        if self.moving and scheduler.is_stopping:          # new command while stopping: keep walking
            scheduler.set_gait(self._walk_gait)
        elif not self.moving and not scheduler.is_stopping and scheduler.is_walking:
            scheduler.set_gait("stand")                    # swings finish, then the scheduler -> stand

    def _gait_period(self, latched: bool = False) -> float:
        """Walk-gait period for the commanded speed.
        latched=True: the period actually in effect (the scheduler only adopts a new one at phase wrap),
        which is what the MPC preview and announced swings must assume"""
        sch = self.scheduler
        if latched and sch.gait.name == self._walk_gait:
            return sch.period_s
        g = sch.gaits[self._walk_gait]
        speed = float(np.linalg.norm(self._v_goal_w()))
        if speed < EPSILON:
            return g.period_s
        return float(np.clip(self.swing.cfg.step_length_m / speed / g.duty, *self._period_range))

    def _begin_push(self, v_w):
        self.com.begin_push(v_w)
        self.scheduler.set_period(self._gait_period())
        self.scheduler.set_gait(self._walk_gait, delay_s=self._push_s)
        self.feet.clear_planned()
        self.mode = Mode.PUSH

    def _end_push(self, tick):
        self.com.end_push()
        self.feet.set_anchor(tick.foot_w)
        self.mode = Mode.WALK

    def _maybe_return_to_stand(self):
        if self.scheduler.is_standing and self.scheduler.stance.all():
            self.com.stop()
            self.mode = Mode.STAND

    # ------------------------------------------------------------------ CoM reference
    def _com_at(self, t_ahead: float):
        return self.com.at(t_ahead, self._v_goal_w(), self._holding, self.scheduler.start_in_s)

    # ------------------------------------------------------------------ contacts / feet
    def _contact_horizon(self) -> List[List[bool]]:
        return self.scheduler.contact_horizon(self.mpc.N, self.mpc.cfg.dt)

    def _predict_com(self, tick: Tick, t_ahead: float) -> np.ndarray:
        """Predicted CoM xy at t_ahead: the reference while a walk is on, else constant-velocity"""
        if self.mode in (Mode.PUSH, Mode.WALK):
            return self._com_at(t_ahead)[0]
        return tick.s0.pos[:2] + tick.s0.linear_vel[:2] * t_ahead # pos + vel * dt

    def _foot_ctx(self, tick: Tick) -> FootContext:
        """Snapshot of what the SwingCoordinator needs; build it right before each call so it sees
        the post-mode-update, post-scheduler state"""
        return FootContext(
            heading_rot2=self._heading_rot2(),
            period_latched=self._gait_period(latched=True),
            com_pred=lambda t: self._predict_com(tick, t),
        )