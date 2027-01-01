from typing import List, Optional, Tuple
from dataclasses import dataclass

import numpy as np

from .leg_controller import LegController
from .trajectory.com_reference import CoMReference

from .mpc.mpc import MPC, MPCResult, State
from .mpc.mpc_problem import build_problem, landing_steps
from .mpc.mpc_runner import MPCRunner
from .mpc.config import *

from .state.state_estimator import StateEstimator, EstimatorConfig, ImuData
from .state.modes import Mode, ModeState, make_modes

from .gait.contact_scheduler import ContactScheduler
from .gait.gait_policy import GaitPolicy

from .trajectory.planners import SwingPlanner, SwingConfig
from .trajectory.touchdown import TouchdownMonitor
from .trajectory.swing_coordinator import SwingCoordinator, FootContext
from .trajectory.hop import HopController, HopConfig

from .command.body_command import BodyCommand
from .command.motion_command import MotionCommand, MotionSnap

from .util.frame import foot_pos_world
from .sensors.contact import FootContactDetector

from .config import *


@dataclass(frozen=True)
class Tick:
    """Everything that is fixed for the duration of one update()"""
    dt: float
    s0: State
    foot_w: np.ndarray      # (4, 3) measured foot positions, world
    motion: MotionSnap      # frozen view of the motion command (velocity, yaw, heading rotation)

@dataclass
class CoreConfig:
    mpc: MPC
    leg_controller: LegController
    solve_period_s: float = 0.03
    ramp_s: float = 1.0
    start_delay_s: float = 0.3                  # STAND -> WALK ramp duration
    walk_accel_mps2: float = 1.0           # CoM reference acceleration limit while walking
    vel_limit_mps: float = 0.3           # clamp on the commanded speed
    walk_foot_offset_x_m: float = -0.005    # nominal foot shift while walking (- = back)
    walk_gait: str = "walk"
    run_gait: str = "run"                  # used above WALK_SPEED_M
    period_range_s: Tuple[float, float] = (0.3, 5.0)   # gait period limits (fast, slow)
    ref_max_lag_m: float = 0.015          # WALK: the CoM reference may lead the measured CoM by at most this
    contact_detector: Optional[FootContactDetector] = None   # if given, call core.sense(data) every tick
    residual: bool = False
    turn_rate_radps: float = TURN_RATE_RADPS  # max yaw rate while turning in place
    k_pos: float = 2.0      # 1/s
    dv_max: float = 0.10    # m/s


class Core:
    def __init__(self, cfg: CoreConfig):
        self.cfg = cfg
        self.mpc = cfg.mpc
        self.lc = cfg.leg_controller
        self.mpc_runner = MPCRunner(cfg.mpc, cfg.solve_period_s)
        self.ramp_s = cfg.ramp_s
        self.t_engaged = 0.0
        self._engaged = False

        # commands
        self.cmd = self.lc.cmd                 # LegCommand: written here, read by the LegController (shared object)
        self.body_cmd = BodyCommand()
        self.motion_cmd = MotionCommand(cfg.vel_limit_mps, stand_yaw_limit=np.deg2rad(15))
        self.start_delay_s = float(cfg.start_delay_s)

        # gait + trajectory
        self.swing = SwingPlanner()
        self.scheduler = ContactScheduler()
        self.gait = GaitPolicy(self.scheduler, self.swing, cfg.period_range_s, walk_gait=cfg.walk_gait, run_gait=cfg.run_gait)
        self.com = CoMReference(walk_accel_mps2=cfg.walk_accel_mps2, max_lag_m=cfg.ref_max_lag_m)
        self.touchdown = TouchdownMonitor(detector=cfg.contact_detector)
        self.feet = SwingCoordinator(
            scheduler=self.scheduler, swing=self.swing, touchdown=self.touchdown, lc=self.lc,
            walk_gait=cfg.walk_gait, mpc_dt=cfg.mpc.cfg.dt,
            vel_filter_tau_s=0.05, retarget_until=0.7
        )

        self.lc.mass_kg = cfg.mpc.cfg.mass

        # state/mode stuff
        self.estimator = StateEstimator(EstimatorConfig(
            foot_rel_body_fn=self.lc.foot_pos_body_m,
            stance_fn=self.lc.stance_flags,
            # process_pos=3.7,
            process_vel_accel=0.265,
            process_foot=12,
            meas_foot_pos=0.000769,
            meas_foot_vel=0.0125,
            meas_foot_height=0.000349,
            high_suspect=80.6,
        ))
        self.state: State = self.estimator.state
        self._modes = make_modes()
        self.mode = Mode.STAND                          # current mode
        self._state: ModeState = self._modes[self.mode] # mode -> move_ state

        self.lean_m = 0.020           # forward CoM offset while walking [m]
        self.mpc_ref_follow = 0.0     # 0 = MPC only sees where the body should move over the horizon (vel tracker w/ pos err removed)
                                      # 1 = MPC pulls the body toward the integrated reference
        self.lean_rate_mps = 0.08     # how fast the lean ramps in/out [m/s]
        self._lean = 0.0              # current lean, heading-x [m]
        self._lean_p = np.zeros(2)    # current lean, world xy (set each tick)

        self.hop = HopController(HopConfig())
        self.hop_pending = False
        self.hop_push_g = None
        self.hop_push_xy = None

        self.feet_yaw = 0.0           # heading the planted feet are lined up with [rad]
        self.recenter_pending = False

        self._res, self._res_age = None, 0.0
        self.lc.mu = cfg.mpc.cfg.mu
        self.lc.clamp_friction = cfg.residual

        self._tick = None              # debugging purposes

    @property
    def swing_err(self) -> np.ndarray:             # log: |swing ref - foot| per leg
        return self.feet.swing_err

    # ------------------------------------------------------------------ sensing
    def sense(self, data) -> None:
        self.touchdown.sense(data) # call sense() before update()

    def set_measured_contact(self, contact, normal_force=None) -> None:
        self.touchdown.feed(contact, normal_force) # NOTE: not called right now

    # ------------------------------------------------------------------ commands
    def set_height(self, z_m: float) -> None:
        self.body_cmd.set_height(z_m)

    def set_attitude(self, roll_rad: float, pitch_rad: float) -> None:
        self.body_cmd.set_attitude(roll_rad, pitch_rad)

    def set_yaw(self, yaw_input: float, dt: float) -> None:
        self.body_cmd.set_yaw(yaw_input, dt)
        return

    def set_velocity(self, vel_xy_mps, yaw_rate=0.0) -> None:
        """Command a body velocity (heading frame: x forward, y left) in m/s.
        Nonzero from STAND starts PUSH -> WALK (once the MPC force ramp has finished);
        zero while walking stops the gait and returns to STAND. Speed is clamped to vel_limit"""
        self.motion_cmd.set_velocity(vel_xy_mps, yaw_rate)

    def request_hop(self, push_g=None, push_xy=None):
        self.hop_pending, self.hop_push_g, self.hop_push_xy = True, push_g, push_xy

    def request_recenter(self) -> None:
        """Step the feet round to the current body heading (only acted on in STAND)"""
        self.recenter_pending = True

    @property
    def look_angle(self) -> float:
        """Commanded body heading relative to the feet [rad], + = left"""
        if self._tick is None:
            return 0.0
        d = self._tick.motion.yaw - self.feet_yaw
        return float(np.arctan2(np.sin(d), np.cos(d)))

    @property
    def holding(self) -> bool:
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
        self.body_cmd.latch_height(z)
        self.lc.z_neutral_m = z
        return z

    def engage(self) -> None:
        self.motion_cmd.engage(self.state.yaw)
        self.body_cmd.reset_trim()
        self.com.engage(self.state.pos[:2])
        self.feet_yaw = self.state.yaw
        self.recenter_pending = False
        self.t_engaged = 0.0
        self.mpc_runner.reset()
        self._res, self._res_age = None, 0.0
        self._engaged = True

    def estimate(self, dt_s: float, imu: ImuData) -> State:
        self.estimator.cfg.touchdown_trust_s = self.scheduler.gait.trust_s
        self.state = self.estimator.update(dt_s, imu)
        return self.state

    # ------------------------------------------------------------------ tick
    def _begin_tick(self, dt_s: float) -> Tick:
        if not self._engaged:
            raise RuntimeError("Core.update() called before reset()/engage()")
        self.t_engaged += dt_s
        self.mpc_runner.advance(dt_s)
        s0 = self.state
        motion = self.motion_cmd.begin_tick(
            s0.yaw, dt_s, self.touchdown.fault,
            turn_ok=(not self.holding and (self.mode == Mode.WALK
                     or (self.mode == Mode.TURN and self.scheduler.start_in_s <= 0.0))),   # turn with the first step
            stand_turn_ok=(self.mode == Mode.STAND and not self.holding and self.t_engaged >= self.ramp_s),
            rate_limit=self.cfg.turn_rate_radps if self.mode == Mode.TURN else None,
        )
        return Tick(dt_s, s0, foot_pos_world(s0, self.lc.foot_pos_body_m()), motion)

    def update(self, dt_s: float) -> Optional[MPCResult]:
        tick = self._begin_tick(dt_s) # frozen state for this dt
        self._tick = tick

        self._update_mode(tick)
        self.mpc.set_state_config(MPC_CONFIGS.get("stand" if self.mode == Mode.STAND else self.scheduler.gait.name, WALK_CONFIG))
        self._update_lean(tick.dt)
        self._lean_p = self.lean_xy(tick)
        self._update_foot_placement_cmd(tick)

        landing_ok = self.touchdown.track(tick.dt)
        self.scheduler.update(tick.dt, landing_ok=landing_ok)           # update contact
        swing_p, swing_v = self.feet.update(tick, self._foot_ctx(tick)) # update trajectory controller
        self.body_cmd.update(tick.dt)   # update body command
        self.body_cmd.update_trim(
            tick.dt, tick.s0.roll, tick.s0.pitch,
            enabled=(self.mode == Mode.STAND
                    and self._force_ramp() >= 1.0
                    and bool(self.scheduler.stance.all())),
        )

        res = self._step_solve(tick)    # mpc solve
        if res is not self._res:
            self._res, self._res_age = res, 0.0
        else:
            self._res_age += tick.dt

        self._publish(swing_p, swing_v) # update new leg command
        return res

    def _publish(self, swing_p_w: np.ndarray, swing_v_w: np.ndarray) -> None:
        """The only place Core writes to the LegCommand"""
        cmd = self.cmd
        cmd.stance = self.scheduler.stance.copy()
        cmd.z_des_m = self.body_cmd.z_ref
        cmd.roll_des, cmd.pitch_des = self.body_cmd.roll_ref, self.body_cmd.pitch_ref
        cmd.yaw_des = self._tick.motion.yaw
        cmd.yaw_rate_des = self._tick.motion.yaw_rate
        cmd.swing_p_w, cmd.swing_v_w = swing_p_w, swing_v_w

        wr = self._state.walk_ref(self)
        if wr is not None:
            ref, vref, anchors = wr
            if not self.cfg.residual:
                wr = (ref + self._lean_p, vref, anchors)
            else:
                if self._res is not None:
                    a = min(1.0, self._res_age / self.mpc.cfg.dt)
                    vref = ((1 - a) * self._res.v0 + a * self._res.v1)[:2]
                wr = (self._tick.s0.pos[:2].copy(), vref, anchors)
        cmd.walk_ref = wr

        cmd.f_world = self.mpc_runner.f_world.copy()
        cmd.force_ramp = self._force_ramp()
        self._state.apply(self, cmd)

    def _force_ramp(self) -> float:
        return min(1.0, self.t_engaged / self.ramp_s) if self.ramp_s > 0 else 1.0 # engaging mpc forces

    def _step_solve(self, tick: Tick) -> Optional[MPCResult]:
        contact_changed = bool(self.scheduler.liftoff.any() or self.scheduler.touchdown.any())
        if not self.mpc_runner.due(contact_changed=contact_changed): # only solve at new dt or contact change
            return self.mpc_runner.last_result
        
        if self.mode == Mode.JUMP:
            return self.mpc_runner.last_result

        contact = self._contact_horizon()
        landing = landing_steps(contact)
        plan = self.feet.announce_targets(tick, self._foot_ctx(tick), landing)
        problem = build_problem(
            self.mpc.N, self.mpc.cfg.dt, tick.s0, tick.foot_w, self.body_cmd, 
            tick.motion.yaw, tick.motion.yaw_rate,
            lambda t: self.com_mpc_at(tick, t),
            contact, landing, plan.planned, plan.target,
        )
        return self.mpc_runner.solve(problem)

    # ------------------------------------------------------------------ mode machine
    def _update_mode(self, tick: Tick) -> None:
        next = self._state.update(self, tick)
        if next is not None and next != self.mode: # new mode -> exit current and enter next
            self._state.exit(self, tick)
            self.mode = next
            self._state = self._modes[next]
            self._state.enter(self, tick)
        self.lc.nom_offset_xy[:, 0] = self.cfg.walk_foot_offset_x_m if self.mode in (Mode.START, Mode.WALK) else 0.0

    def _update_foot_placement_cmd(self, tick: Tick) -> None:
        self.swing.vel_cmd = tick.motion.v_world if self._state.tracks_command else np.zeros(2)

    def _predict_com(self, tick: Tick, t_ahead: float):
        return self._state.predict_com(self, tick, t_ahead)

    # ------------------------------------------------------------------ CoM reference
    def com_at(self, tick: Tick, t_ahead: float):
        return self.com.at(t_ahead, self.holding, self.scheduler.start_in_s, tick.motion.vel_heading, tick.motion.yaw, tick.motion.yaw_rate)

    # ------------------------------------------------------------------ contacts / feet
    def _contact_horizon(self) -> List[List[bool]]:
        return self.scheduler.contact_horizon(self.mpc.N, self.mpc.cfg.dt)

    # ------------------------------------------------------------------ fore-aft lean
    def _foot_ctx(self, tick: Tick) -> FootContext:
        """Snapshot of what the SwingCoordinator needs; build it right before each call so it sees
        the post-mode-update, post-scheduler state"""
        return FootContext(
            heading_rot2=tick.motion.rot2,
            period_latched=self.gait.period(tick.motion.gait_speed, latched=True),
            com_pred=lambda t: self._predict_com(tick, t),
            yaw_rate=tick.motion.yaw_rate,
            raibert=self.mode not in (Mode.RECENTER, Mode.TURN),   # in place: land on neutral
        )

    def lean_xy(self, tick: Tick) -> np.ndarray:
        return self._lean * tick.motion.rot2[:, 0]          # heading x axis in world

    def _update_lean(self, dt: float) -> None:
        leaning = (self.mode in [Mode.WALK] and not self.scheduler.is_stopping) # can't add in START cuz mpc sees it
        lean_step = self.lean_rate_mps * dt
        lean_target = self.lean_m if leaning else 0.0
        self._lean += float(np.clip(lean_target - self._lean, -lean_step, lean_step))

    def com_mpc_at(self, tick: Tick, t_ahead: float):
        pos, vel = self.com_at(tick, t_ahead)
        if self.mode != Mode.WALK:
            return pos + self.lean_xy(tick), vel
        p0, _ = self.com_at(tick, 0.0)
        body = tick.s0.pos[:2]
        if not self.cfg.residual:
            a = self.mpc_ref_follow
            return body + a * (p0 - body) + (pos - p0), vel
        dv = np.clip(self.cfg.k_pos * (p0 + self._lean_p - body), -self.cfg.dv_max, self.cfg.dv_max) # MPC deals with lag & lean
        return body + (pos - p0) + dv * t_ahead, vel + dv