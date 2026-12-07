import warnings
from typing import List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum, IntEnum, auto

import numpy as np

from .leg_controller import LegController
from .mpc import MPC, MPCProblem, MPCResult, State, NX, NUM_LEGS
from .state_estimator import StateEstimator, EstimatorConfig, ImuData
from .contact_scheduler import ContactScheduler
from .planners import SwingPlanner, SwingConfig, StancePlanner
from .util.frame import rot_from_rpy, vec3_mm_to_np_m
from .util.math import wrap, slew
from .sensors.contact import FootContactDetector

class Mode(Enum):
    STAND = auto()
    PUSH = auto()
    WALK = auto()
    TAIL = auto()      # not implemented yet: WALK goes straight back to STAND once the feet are down


class TD(IntEnum):
    """Per-leg touchdown state (only meaningful while the scheduler has the leg parked)."""
    NONE = 0      # normal swing / stance: nominal timing is trusted
    PROBE = 1     # swing is over but no confirmed contact: reach down below the nominal ground
    RETRY = 2     # probe timed out: lift and re-place the foot near its neutral position


@dataclass
class TouchdownConfig:
    confirm_s: float = 0.010          # measured contact must persist this long before stance is granted
    overshoot_m: float = 0.005        # swing target is planned this far below the ground estimate
    probe_descent_mps: float = 0.1   # PROBE: target keeps sinking at this speed ...
    probe_max_depth_m: float = 0.03   # ... down to this depth below the ground estimate
    timeout_s: float = 0.12           # PROBE longer than this -> RETRY
    retry_s: float = 0.25             # duration of the re-placement mini swing
    max_retries: int = 2              # after this many failed retries: fault (command zeroed, keep probing)


class Core:
    """Holds x/y/yaw/height/roll/pitch with the MPC; the ContactScheduler decides which feet are
    in stance (that mask goes into the MPC and the estimator) and the SwingPlanner moves the
    swing feet. Stance feet are never commanded by the swing code.

    Core writes a LegCommand (self.cmd, shared with the LegController) every tick; the
    LegController only reads it.

    Walking (command with set_velocity, heading-frame xy velocity):
        STAND : all feet down, CoM held.
        PUSH  : entered from STAND when a nonzero velocity is commanded. All four feet stay down
                for push_s while the StancePlanner ramps the CoM velocity 0 -> v (min-jerk), so the
                stance legs push back. The MPC contact horizon already shows the first swing of the
                walk gait (shifted by the time left in the push), so it unloads that foot and loads
                the others ahead of time.
        WALK  : the ContactScheduler runs the "walk" gait; the CoM reference velocity slews toward
                the command (walk_acc_mps2) and the swing feet land at Raibert targets.
        Touchdown confirmation: the ContactScheduler only owns the NOMINAL gait timing. If
                set_measured_contact() is fed every tick, a swing leg is not granted stance until its
                foot has measured contact for td_cfg.confirm_s; until then the scheduler is parked
                (see ContactScheduler.update), the foot probes down, retries, and finally faults.
                scheduler.stance is therefore the EFFECTIVE contact state used by the LegController, the
                estimator and the MPC, so all three always agree.
        (TAIL : not implemented.) A zero command asks the scheduler to stop: swings in progress
                finish, then the mode returns to STAND and the CoM is held where the reference is.
    """

    def __init__(
        self,
        mpc: MPC,
        leg_controller: LegController,
        z_des_m: float,
        z_neutral_m: Optional[float] = None,   # height the neutral foot pose corresponds to
        solve_period_s: float = 0.03,
        ramp_s: float = 1.0,
        z_rate_mps: float = 0.2,              # height command slew rate
        z_range_m: tuple = (0.10, 0.30),       # set to the reachable range of your legs
        attitude_rate_rps: float = 0.2,             # roll/pitch command slew rate
        attitude_limit_rad: float = 0.5,           # roll/pitch command clamp
        push_s: float = 0.3,                  # STAND -> WALK ramp duration
        walk_acc_mps2: float = 0.5,           # CoM reference acceleration limit while walking
        vel_limit_mps: float = 0.3,           # clamp on the commanded speed
        walk_gait: str = "walk",
        period_range_s: Tuple[float, float] = (0.8, 5.0),   # gait period limits (fast, slow)
        td_cfg: Optional[TouchdownConfig] = None,
        ref_lag_max_m: float = 0.04,          # WALK: the CoM reference may lead the measured CoM by at most this
        contact_detector: Optional["FootContactDetector"] = None,   # if given, call core.sense(data) every tick
    ):
        self.mpc = mpc
        self.lc = leg_controller
        self.cmd = self.lc.cmd                 # LegCommand: written here, read by the LegController (shared object)
        self.solve_period_s = solve_period_s
        self.ramp_s = ramp_s
        self._t_engaged = 0.0
        self._t_since = 1e9

        self.z_range = z_range_m
        self.z_rate = z_rate_mps
        self.z_cmd = z_des_m                   # commanded height
        self.z_ref = z_des_m                   # slewed height actually used
        self.lc.z_neutral_m = z_neutral_m if z_neutral_m is not None else z_des_m
        self.cmd.z_des_m = self.z_ref

        self.attitude_rate = attitude_rate_rps
        self.attitude_limit = attitude_limit_rad
        self.roll_cmd = self.pitch_cmd = 0.0
        self.roll_ref = self.pitch_ref = 0.0
        self.cmd.roll_des = self.cmd.pitch_des = 0.0

        self.yaw_des: Optional[float] = None   # latched on the first solve
        self._hold_xy: Optional[np.ndarray] = None

        self.scheduler = ContactScheduler()
        self.swing = SwingPlanner()
        self.stance = StancePlanner()     # push-back / CoM advance of the stance legs

        self.last_result: Optional[MPCResult] = None
        self._f_world = np.zeros((NUM_LEGS, 3))
        self.lc.mass_kg = mpc.cfg.mass

        self.estimator = StateEstimator(EstimatorConfig(
            foot_rel_body_fn=lambda: np.array([vec3_mm_to_np_m(p) for p in self.lc.foot_positions_body()]), 
            stance_fn=self.lc.stance_flags
        ))
        self.state: State = self.estimator.state
        self.mode = Mode.STAND

        # walking
        self.vel_cmd = np.zeros(2)                   # commanded velocity, heading frame [m/s]
        self.vel_limit = float(vel_limit_mps)
        self._v_eps = 1e-3                           # |cmd| below this counts as "stop"
        self._push_s = float(push_s)
        self._walk_accel = float(walk_acc_mps2)
        self._walk_gait = walk_gait
        self._ref_lag_max = float(ref_lag_max_m)
        self.ref_lag = 0.0                           # |CoM reference - measured CoM| in WALK [m] (for logging)
        self._period_range = (float(period_range_s[0]), float(period_range_s[1]))
        self._base_xy: Optional[np.ndarray] = None   # CoM reference at the start of PUSH
        self._ref_xy = np.zeros(2)                   # WALK: CoM reference position (world)
        self._v_ref = np.zeros(2)                    # WALK: CoM reference velocity (world)
        self._planned = np.zeros(NUM_LEGS, dtype=bool) # legs whose landing target is already planned; cleared at touchdown
        self._anchor_w = np.zeros((NUM_LEGS, 3))     # world position each foot was planted at (touchdown, or the start of the walk)

        # touchdown confirmation
        self.td_cfg = td_cfg or TouchdownConfig()
        self._dt = 0.001
        self.detector = contact_detector
        self._meas: Optional[np.ndarray] = None      # measured foot contact (4,) bool, None = no detector
        self._fn = np.zeros(NUM_LEGS)                # measured foot normal force [N]
        self._contact_t = np.zeros(NUM_LEGS)         # how long the measured contact has been continuous [s]
        self._landing_ok: Optional[np.ndarray] = None
        self._holding = False                        # scheduler parked this tick (some leg awaits contact)
        self._td_state = np.zeros(NUM_LEGS, dtype=int)
        self._t_wait = np.zeros(NUM_LEGS)            # PROBE time since the last (re)start [s]
        self._t_retry = np.zeros(NUM_LEGS)
        self._retries = np.zeros(NUM_LEGS, dtype=int)
        self.fault = False                           # a foot never found the ground (see _await_ref)
        # logs
        self.swing_err = np.zeros(NUM_LEGS)          # per tick: |swing ref - foot| (world) [m], 0 if not swinging
        self.contact_meas = np.ones(NUM_LEGS, dtype=bool)   # per tick: measured contact
        self.contact_force_n = np.zeros(NUM_LEGS)    # per tick: measured normal force [N]

    # ------------------------------------------------------------------
    def sense(self, data) -> None:
        """Run the owned FootContactDetector on the MuJoCo data and feed the result to the touchdown
        logic. Call EVERY tick, before update():
            core.sense(data); core.update(dt)"""
        if self.detector is None:
            raise RuntimeError("Core was built without a contact_detector")
        contact = self.detector.update(data)
        self.set_measured_contact(contact, self.detector.normal_force)

    def set_measured_contact(self, contact, normal_force=None) -> None:
        """Feed a contact measurement EVERY tick, before update() (sense() does this for you when
        Core owns the detector): core.set_measured_contact(det.update(data), det.normal_force)"""
        self._meas = np.asarray(contact, dtype=bool).reshape(NUM_LEGS).copy()
        self._fn = (np.zeros(NUM_LEGS) if normal_force is None
                    else np.asarray(normal_force, dtype=float).reshape(NUM_LEGS).copy())

    # ------------------------------------------------------------------
    def set_height(self, z_m: float) -> None:
        self.z_cmd = float(np.clip(z_m, *self.z_range))

    def set_attitude(self, roll_rad: float, pitch_rad: float) -> None:
        self.roll_cmd = float(np.clip(roll_rad, -self.attitude_limit, self.attitude_limit))
        self.pitch_cmd = float(np.clip(pitch_rad, -self.attitude_limit, self.attitude_limit))

    def set_velocity(self, vel_xy_mps) -> None:
        """Command a body velocity (heading frame: x forward, y left) in m/s.
        Nonzero from STAND starts PUSH -> WALK (once the MPC force ramp has finished);
        zero while walking stops the gait and returns to STAND. Speed is clamped to vel_limit."""
        v = np.asarray(vel_xy_mps, dtype=float).reshape(2).copy()
        n = float(np.linalg.norm(v))
        if n > self.vel_limit:
            v *= self.vel_limit / n
        self.vel_cmd = v

    @property
    def moving(self) -> bool:
        return float(np.linalg.norm(self.vel_cmd)) > self._v_eps

    def reset(self, p0: np.ndarray, v0: np.ndarray, imu: ImuData) -> None:
        self.estimator.reset(p0, v0, imu)

    def estimate(self, dt_s: float, imu: ImuData) -> State:
        self.state = self.estimator.update(dt_s, imu)
        return self.state

    def _foot_world(self, s0: State) -> np.ndarray:
        """Measured foot positions, world frame (4, 3) [m]."""
        R = rot_from_rpy(np.array([s0.roll, s0.pitch, s0.yaw]))
        return np.array([s0.pos + R @ vec3_mm_to_np_m(p) for p in self.lc.foot_positions_body()])

    # ------------------------------------------------------------------
    def update(self, dt_s: float) -> Optional[MPCResult]:
        # time stuff
        self._t_since += dt_s
        self._t_engaged += dt_s
        self._dt = dt_s

        # mode machine first, so a gait started at the end of PUSH lifts its first foot this tick
        self._update_mode(dt_s)

        # update leg trajectories
        self._track_contact(dt_s)
        self.scheduler.update(dt_s, landing_ok=self._landing_ok)
        self._holding = bool(self.scheduler.awaiting.any())
        self.cmd.stance = self.scheduler.stance.copy()
        self._update_swing()
        self._update_stance_legs()

        self._update_orientation(dt_s)

        # solve only if contact changed or @ mpc solve period
        contact_changed = bool(self.scheduler.liftoff.any() or self.scheduler.touchdown.any())
        if self._t_since < self.solve_period_s and not contact_changed:
            return self.last_result
        self._t_since = 0.0

        # state
        s0 = self.state
        if self.yaw_des is None:
            self.yaw_des = s0.yaw
        if self._hold_xy is None:
            self._hold_xy = s0.pos[:2].copy()
        self.yaw_des = s0.yaw + wrap(self.yaw_des - s0.yaw)

        # build mpc
        x_ref = self._reference(s0)
        contact = self._contact_horizon()
        self._announce_targets(s0, contact)
        feet = self._foot_rel_pos(s0, x_ref, contact)

        # solve mpc
        res = self.mpc.solve(MPCProblem(x0=s0, x_ref=x_ref, foot_rel_pos=feet, contact=contact))
        self.last_result = res
        if res.success:                       # on failure keep the last good forces
            self._f_world = res.u0.foot_ground_force.copy()
        ramp = min(1.0, self._t_engaged / self.ramp_s) if self.ramp_s > 0 else 1.0
        self.cmd.f_world, self.cmd.force_ramp = self._f_world.copy(), ramp
        return res

    def _update_orientation(self, dt_s: float):
        # slew the height every tick so the legs and the MPC see the same smooth reference
        self.z_ref = slew(self.z_ref, self.z_cmd, self.z_rate, dt_s)
        self.cmd.z_des_m = self.z_ref
        self.roll_ref = slew(self.roll_ref, self.roll_cmd, self.attitude_rate, dt_s)
        self.pitch_ref = slew(self.pitch_ref, self.pitch_cmd, self.attitude_rate, dt_s)
        self.cmd.roll_des, self.cmd.pitch_des = self.roll_ref, self.pitch_ref

    # ------------------------------------------------------------------ mode machine
    def _v_goal_w(self) -> np.ndarray:
        """Commanded velocity in the world frame (zero when stopped)."""
        if not self.moving:
            return np.zeros(2)
        yaw = self.state.yaw if self.yaw_des is None else self.yaw_des
        return rot_from_rpy(np.array([0.0, 0.0, yaw]))[:2, :2] @ self.vel_cmd

    def _update_mode(self, dt: float) -> None:
        v_goal = self._v_goal_w()
        scheduler = self.scheduler

        if self.mode == Mode.STAND:
            ready = (self._t_engaged >= self.ramp_s and self.yaw_des is not None
                     and self._hold_xy is not None and scheduler.gait.name == "stand"
                     and not scheduler.is_stopping and scheduler.stance.all())
            if self.moving and ready:
                self._begin_push(v_goal)

        elif self.mode == Mode.PUSH:
            self.stance.update(dt)                       # CoM advance: stance feet push back
            self._hold_xy = self._base_xy + self.stance.shift
            if self.stance.t >= self._push_s:
                self._end_push()

        elif self.mode == Mode.WALK:
            # slew the reference velocity toward the command and integrate the reference position
            # (while a foot waits for the ground the reference stops, so the body does not run away
            #  from a gait that is parked)
            v_target = np.zeros(2) if self._holding else v_goal
            dv = v_target - self._v_ref
            n = float(np.linalg.norm(dv))
            step = self._walk_accel * dt
            self._v_ref = v_target.copy() if n <= step else self._v_ref + dv / n * step
            self._ref_xy = self._ref_xy + self._v_ref * dt
            # governor: never let the reference run away from the body (the stance springs and the
            # foot placement are all relative to it; a body that lags only gets a bounded error)
            lag = self._ref_xy - self.state.pos[:2]
            self.ref_lag = float(np.linalg.norm(lag))
            if self.ref_lag > self._ref_lag_max:
                self._ref_xy = self.state.pos[:2] + lag * (self._ref_lag_max / self.ref_lag)
            self._hold_xy = self._ref_xy.copy()

            if self.moving:                              # gait speed follows the command (latched at phase wrap)
                scheduler.set_period(self._gait_period())
            if self.moving and scheduler.is_stopping:          # new command while stopping: keep walking
                scheduler.set_gait(self._walk_gait)
            elif not self.moving and not scheduler.is_stopping and scheduler.gait.name != "stand":
                scheduler.set_gait("stand")                    # swings finish, then the scheduler -> stand
            # TODO(TAIL): ramp down / settle before returning to STAND
            if scheduler.gait.name == "stand" and scheduler.stance.all():
                self._v_ref = np.zeros(2)
                self.mode = Mode.STAND

        # foot placement follows the command while a walk is on (or about to start)
        self.swing.vel_cmd = v_goal.copy() if self.mode in (Mode.PUSH, Mode.WALK) else np.zeros(2)

    def _gait_period(self) -> float:
        """Walk-gait period for the commanded speed. A foot is in stance for T_stance = duty*period
        and the body moves v*T_stance over that time, so a nominal stride of step_length_m needs
        T_stance = step_length / |v|: faster command -> shorter period. Clamped to period_range_s (if
        clamped the stride becomes v*T_stance, which Raibert foot placement follows automatically)."""
        g = self.scheduler.gaits[self._walk_gait]
        speed = float(np.linalg.norm(self._v_goal_w()))
        if speed < self._v_eps:
            return self.scheduler.period_s if self.scheduler.gait.name == self._walk_gait else g.period_s
        return float(np.clip(self.swing.cfg.step_length_m / speed / g.duty, *self._period_range))

    def _walk_period(self) -> float:
        """Period the MPC preview / announced swings should assume."""
        return self.scheduler.period_s if self.scheduler.gait.name == self._walk_gait else self._gait_period()

    def _begin_push(self, v_w: np.ndarray) -> None:
        g = self.scheduler.gaits[self._walk_gait]
        T_swing = (1.0 - g.duty) * self._gait_period()
        horizon_s = self.mpc.N * self.mpc.cfg.dt
        if horizon_s < self._push_s + T_swing:
            warnings.warn(f"MPC horizon {horizon_s:.2f}s < push+swing {self._push_s + T_swing:.2f}s: the MPC will not see the first landing")
        self.stance.shift = np.zeros(2)                  # reference is measured from the hold point
        self._base_xy = self._hold_xy.copy()
        # long hold: PUSH ends on its own clock (push_s), the ramp-down part is never used
        self.stance.begin(v_w, self._push_s, 10.0, 1e-3)
        self._planned[:] = False
        self.mode = Mode.PUSH

    def _end_push(self) -> None:
        """Hand the CoM reference from the StancePlanner ramp to the walking reference and start
        the gait (first liftoff happens in this tick's scheduler update)."""
        pos, vel = self.stance.profile(self.stance.t)
        self._ref_xy = self._base_xy + pos
        self._v_ref = vel.copy()
        self._hold_xy = self._ref_xy.copy()
        self.stance.active = False
        self.stance.v_cmd = np.zeros(2)
        self.stance.shift = np.zeros(2)
        self._anchor_w = self._foot_world(self.state)
        self.scheduler.set_period(self._gait_period())
        self.scheduler.set_gait(self._walk_gait)
        self.mode = Mode.WALK

    def _update_stance_legs(self) -> None:
        """Stance-leg commands: CoM shift while pushing (the hold spring follows it), walk reference
        while walking (the walk stance impedance anchors the feet in the world)."""
        self.cmd.com_shift_w = self.stance.shift.copy() if self.mode == Mode.PUSH else np.zeros(2)
        self.cmd.walk_ref = ((self._ref_xy.copy(), self._v_ref.copy(), self._anchor_w.copy())
                             if self.mode == Mode.WALK else None)

    # ------------------------------------------------------------------ CoM reference
    @staticmethod
    def _extrap(p: np.ndarray, v: np.ndarray, v_goal: np.ndarray, acc: float, t: float):
        """Position/velocity t seconds ahead when velocity slews from v to v_goal at acc."""
        dv = v_goal - v
        n = float(np.linalg.norm(dv))
        if n < 1e-9:
            return p + v * t, v.copy()
        u, tr = dv / n, n / acc
        if t <= tr:
            return p + v * t + 0.5 * acc * t * t * u, v + acc * t * u
        pr = p + v * tr + 0.5 * acc * tr * tr * u
        return pr + v_goal * (t - tr), v_goal.copy()

    def _com_ref(self, t_ahead: float) -> Tuple[np.ndarray, np.ndarray]:
        """CoM reference (world xy position, velocity) t_ahead seconds from now."""
        if self.mode == Mode.PUSH:
            t = self.stance.t + t_ahead
            if t <= self._push_s:
                pos, vel = self.stance.profile(t)
                return self._base_xy + pos, vel
            pos, vel = self.stance.profile(self._push_s)
            return self._extrap(self._base_xy + pos, vel, self._v_goal_w(), self._walk_accel, t - self._push_s)
        if self.mode == Mode.WALK:
            v_goal = np.zeros(2) if self._holding else self._v_goal_w()
            return self._extrap(self._ref_xy, self._v_ref, v_goal, self._walk_accel, t_ahead)
        return self._hold_xy.copy(), np.zeros(2)

    def _reference(self, s0: State) -> List[np.ndarray]:
        out = []
        for k in range(self.mpc.N):
            x = np.zeros(NX)
            x[0] = self.roll_ref
            x[1] = self.pitch_ref
            x[2] = self.yaw_des
            x[5] = self.z_ref
            x[12] = s0.g
            pos, vel = self._com_ref((k + 1) * self.mpc.cfg.dt)
            x[3:5] = pos
            x[9:11] = vel
            out.append(x)
        return out

    # ------------------------------------------------------------------ contacts / feet
    def _contact_horizon(self) -> List[List[bool]]:
        """MPC contact mask. In PUSH the scheduler is still in stand, so the walk gait is
        previewed here: all stance for the time left in the push, then the gait from phase 0."""
        N, dt = self.mpc.N, self.mpc.cfg.dt
        if self.mode != Mode.PUSH:
            return self.scheduler.contact_horizon(N, dt)
        g = self.scheduler.gaits[self._walk_gait]
        period = self._walk_period()
        off = np.asarray(g.offsets)
        t_rem = max(0.0, self._push_s - self.stance.t)
        out = []
        for k in range(N):
            tau = k * dt
            if tau < t_rem:
                out.append([True] * NUM_LEGS)
            else:
                st = (((tau - t_rem) / period + off) % 1.0) < g.duty
                out.append([bool(s) for s in st])
        return out

    def _plan_swing(self, i: int, foot_w: np.ndarray, s0: State, T_swing: float, T_stance: float,
                    t_td: float, announce: bool = False) -> None:
        """Plan leg i's swing (start, Raibert target, ground z). t_td = time until touchdown. With
        announce=True the leg is still in stance: only the target is stored (swing stays inactive)
        so the MPC can see the landing; the real plan is redone at liftoff."""
        yaw = s0.yaw if self.yaw_des is None else self.yaw_des
        Rz2 = rot_from_rpy(np.array([0.0, 0.0, yaw]))[:2, :2]
        if self.mode in (Mode.PUSH, Mode.WALK):
            com_pred = self._com_ref(t_td)[0]            # hip at touchdown: predicted CoM reference
        else:
            com_pred = s0.pos[:2] + s0.linear_vel[:2] * t_td
        others = [j for j in np.flatnonzero(self.scheduler.stance) if j != i]
        z_g = float(foot_w[others, 2].mean()) if others else float(foot_w[i, 2])
        hip_xy = com_pred + Rz2 @ self.lc.nominal_foot_body_m(i)[:2]

        # target slightly below the ground estimate: the foot arrives with a little force instead
        # of hovering at zero force where the contact detector flickers
        self.swing.begin(i, foot_w[i], hip_xy, s0.linear_vel[:2], z_g - self.td_cfg.overshoot_m, T_swing, T_stance)
        if announce:
            self.swing.active[i] = False
        self._planned[i] = True

    def _announce_targets(self, s0: State, contact: List[List[bool]]) -> None:
        """For every leg that is down now but will swing and land inside the MPC horizon (this
        includes the push, when the foot is still down), store its landing target. Re-done every
        solve so it follows the current command."""
        g = self.scheduler.gaits[self._walk_gait]
        period = self._walk_period()
        T_swing, T_stance = (1.0 - g.duty) * period, g.duty * period
        dt = self.mpc.cfg.dt
        foot_w = self._foot_world(s0)
        for i in range(NUM_LEGS):
            if not self.scheduler.stance[i]:                 # already swinging: planned at liftoff
                continue
            left = False
            for k in range(self.mpc.N):
                if not contact[k][i]:
                    left = True
                elif left:
                    self._plan_swing(i, foot_w, s0, T_swing, T_stance, t_td=k * dt, announce=True)
                    break

    # ------------------------------------------------------------------ touchdown confirmation
    def _track_contact(self, dt: float) -> None:
        """Contact run length per foot -> which landings may be granted this tick."""
        if self._meas is None:
            self._landing_ok = None                      # no detector: trust the nominal schedule
            return
        self._contact_t = np.where(self._meas, self._contact_t + dt, 0.0)
        self._landing_ok = self._contact_t >= self.td_cfg.confirm_s
        self.contact_meas = self._meas.copy()
        self.contact_force_n = self._fn.copy()

    def _await_ref(self, i: int, dt: float, foot_w: np.ndarray, s0: State) -> Tuple[np.ndarray, np.ndarray]:
        """Swing reference of leg i while the scheduler is parked on it (swing over, no contact yet).
        PROBE : hold the landing xy and sink the target below the ground estimate.
        RETRY : timed out -> mini swing back to the neutral foot position (new Raibert-free target).
        After max_retries failed retries the leg is declared faulty: the velocity command is zeroed
        (the gait stops once the foot lands) and the foot keeps probing at full depth."""
        c = self.td_cfg
        if self._td_state[i] == TD.NONE:
            self._td_state[i], self._t_wait[i] = TD.PROBE, 0.0

        if self._td_state[i] == TD.PROBE:
            self._t_wait[i] += dt
            if self._t_wait[i] > c.timeout_s:
                if self._retries[i] < c.max_retries:
                    self._retries[i] += 1
                    self._plan_swing(i, foot_w, s0, c.retry_s, 0.0, t_td=c.retry_s)
                    self._td_state[i], self._t_retry[i] = TD.RETRY, 0.0
                elif not self.fault:
                    self.fault = True
                    self.vel_cmd = np.zeros(2)
                    warnings.warn(f"leg {i} never found the ground after {c.max_retries} retries: "
                                  "velocity command zeroed, still probing")

        if self._td_state[i] == TD.RETRY:
            self._t_retry[i] += dt
            u = min(1.0, self._t_retry[i] / c.retry_s)
            p, v = self.swing.sample(i, u)
            if u >= 1.0:
                self._td_state[i], self._t_wait[i] = TD.PROBE, 0.0
            return p, v

        depth = min(c.probe_max_depth_m, c.probe_descent_mps * self._t_wait[i])
        p = self.swing.target[i].copy()
        p[2] -= depth
        v = np.zeros(3)
        if depth < c.probe_max_depth_m:
            v[2] = -c.probe_descent_mps
        return p, v

    def _update_swing(self) -> None:
        scheduler, s0 = self.scheduler, self.state
        foot_w = self._foot_world(s0)
        dt = self._dt                                    # control tick

        for i in np.flatnonzero(scheduler.touchdown):          # swing finished (contact confirmed)
            self.swing.end(i)
            self._planned[i] = False
            self._anchor_w[i] = foot_w[i]
            self._td_state[i] = TD.NONE

        if scheduler.liftoff.any():                            # (re)plan the swing once, at liftoff
            g = scheduler.gait
            T_swing, T_stance = scheduler.swing_time_s, g.duty * scheduler.period_s
            for i in np.flatnonzero(scheduler.liftoff):
                self._plan_swing(int(i), foot_w, s0, T_swing, T_stance, t_td=T_swing)
                self._retries[i] = 0

        p_ref, v_ref = foot_w.copy(), np.zeros((NUM_LEGS, 3))
        prog = scheduler.swing_progress()
        self.swing_err[:] = 0.0
        for i in np.flatnonzero(~scheduler.stance):
            if not self.swing.active[i]:
                continue
            if scheduler.awaiting[i]:
                p_ref[i], v_ref[i] = self._await_ref(int(i), dt, foot_w, s0)
            else:
                p_ref[i], v_ref[i] = self.swing.sample(i, prog[i])
            self.swing_err[i] = float(np.linalg.norm(p_ref[i] - foot_w[i]))
        self.cmd.swing_p_w, self.cmd.swing_v_w = p_ref, v_ref   # only used for legs that are in swing

    def _foot_rel_pos(self, s0: State, x_ref: List[np.ndarray], contact: List[List[bool]]) -> List[np.ndarray]:
        """Stance feet: measured world position (true lever arms). A planned foot that is (or will
        be) in the air at some earlier horizon step and is in stance again at step k lands at its
        planned swing target. This also covers the push phase, when the foot is still down."""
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