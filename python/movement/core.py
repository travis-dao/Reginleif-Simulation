import warnings
from typing import List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum, IntEnum, auto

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
    probe_descent_mps: float = 0.05   # PROBE: target keeps sinking at this speed ...
    probe_max_depth_m: float = 0.03   # ... down to this depth below the ground estimate
    timeout_s: float = 0.12           # PROBE longer than this -> RETRY
    retry_s: float = 0.25             # duration of the re-placement mini swing
    max_retries: int = 2              # after this many failed retries: fault (command zeroed, keep probing)


@dataclass
class TouchdownRecord:
    leg: int
    t_liftoff: float          # [s] sim time of the liftoff
    t_sched_td: float         # nominal landing time = liftoff + planned swing time
    t_first_contact: float    # start of the contact run that was confirmed
    t_confirmed: float        # stance granted (effective touchdown)
    delay_s: float            # t_confirmed - t_sched_td  (> 0: ground came late)
    normal_force_n: float     # foot normal force when stance was granted
    retries: int
    swing_err_rms_m: float    # |swing reference - measured foot|, world frame, over the whole swing
    swing_err_max_m: float


class Core:
    """Holds x/y/yaw/height/roll/pitch with the MPC; the ContactScheduler decides which feet are
    in stance (that mask goes into the MPC and the estimator) and the SwingPlanner moves the
    swing feet. Stance feet are never commanded by the swing code.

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
                sched.stance is therefore the EFFECTIVE contact state used by the LegController, the
                estimator and the MPC, so all three always agree.
        (TAIL : not implemented.) A zero command asks the scheduler to stop: swings in progress
                finish, then the mode returns to STAND and the CoM is held where the reference is.
    """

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
        push_s: float = 0.2,                  # STAND -> WALK ramp duration
        walk_acc_mps2: float = 0.5,           # CoM reference acceleration limit while walking
        vel_limit_mps: float = 0.3,           # clamp on the commanded speed
        walk_gait: str = "walk",
        period_range_s: Tuple[float, float] = (0.8, 5.0),   # gait period limits (fast, slow)
        td_cfg: Optional[TouchdownConfig] = None,
        ref_lag_max_m: float = 0.04,          # WALK: the CoM reference may lead the measured CoM by at most this
        verbose_td: bool = True,              # print one line per touchdown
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
        self.pitch_ref = 0.0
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

        # walking
        self.vel_cmd = np.zeros(2)                   # commanded velocity, heading frame [m/s]
        self.vel_limit = float(vel_limit_mps)
        self._v_eps = 1e-3                           # |cmd| below this counts as "stop"
        self._push_s = float(push_s)
        self._walk_acc = float(walk_acc_mps2)
        self._walk_gait = walk_gait
        self._ref_lag_max = float(ref_lag_max_m)
        self.ref_lag = 0.0                           # |CoM reference - measured CoM| in WALK [m] (for logging)
        self._period_range = (float(period_range_s[0]), float(period_range_s[1]))
        self._base_xy: Optional[np.ndarray] = None   # CoM reference at the start of PUSH
        self._ref_xy = np.zeros(2)                   # WALK: CoM reference position (world)
        self._v_ref = np.zeros(2)                    # WALK: CoM reference velocity (world)
        # legs whose landing target is already planned (announced or swinging); cleared at touchdown
        self._planned = np.zeros(NUM_LEGS, dtype=bool)
        # world position each foot was planted at (touchdown, or the start of the walk)
        self._anchor_w = np.zeros((NUM_LEGS, 3))

        # touchdown confirmation
        self.td_cfg = td_cfg or TouchdownConfig()
        self.verbose_td = verbose_td
        self._t = 0.0                                # sim time since construction [s]
        self._dt = 0.001
        self._meas: Optional[np.ndarray] = None      # measured foot contact (4,) bool, None = no detector
        self._fn = np.zeros(NUM_LEGS)                # measured foot normal force [N]
        self._contact_t = np.zeros(NUM_LEGS)         # how long the measured contact has been continuous [s]
        self._landing_ok: Optional[np.ndarray] = None
        self._holding = False                        # scheduler parked this tick (some leg awaits contact)
        self._td_state = np.zeros(NUM_LEGS, dtype=int)
        self._t_wait = np.zeros(NUM_LEGS)            # PROBE time since the last (re)start [s]
        self._t_retry = np.zeros(NUM_LEGS)
        self._retries = np.zeros(NUM_LEGS, dtype=int)
        self._t_liftoff = np.zeros(NUM_LEGS)
        self._t_sched_td = np.zeros(NUM_LEGS)
        self._err_sq = np.zeros(NUM_LEGS)
        self._err_n = np.zeros(NUM_LEGS)
        self._err_max = np.zeros(NUM_LEGS)
        self.fault = False                           # a foot never found the ground (see _await_ref)
        # logs
        self.td_log: List[TouchdownRecord] = []
        self.swing_err = np.zeros(NUM_LEGS)          # per tick: |swing ref - foot| (world) [m], 0 if not swinging
        self.contact_meas = np.ones(NUM_LEGS, dtype=bool)   # per tick: measured contact
        self.contact_force_n = np.zeros(NUM_LEGS)    # per tick: measured normal force [N]

    # ------------------------------------------------------------------
    def set_measured_contact(self, contact, normal_force=None) -> None:
        """Feed the FootContactDetector result EVERY tick, before update():
            core.set_measured_contact(det.update(data), det.normal_force)
        Without it the nominal schedule is trusted (old behaviour)."""
        self._meas = np.asarray(contact, dtype=bool).reshape(NUM_LEGS).copy()
        self._fn = (np.zeros(NUM_LEGS) if normal_force is None
                    else np.asarray(normal_force, dtype=float).reshape(NUM_LEGS).copy())

    def dump_td_log(self, path: str) -> None:
        import csv
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(TouchdownRecord.__dataclass_fields__.keys())
            for r in self.td_log:
                w.writerow(list(r.__dict__.values()))

    # ------------------------------------------------------------------
    def set_height(self, z_m: float) -> None:
        self.z_cmd = float(np.clip(z_m, *self.z_range))

    def set_attitude(self, roll_rad: float, pitch_rad: float) -> None:
        self.roll_cmd = float(np.clip(roll_rad, -self.att_limit, self.att_limit))
        self.pitch_cmd = float(np.clip(pitch_rad, -self.att_limit, self.att_limit))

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
        """Call EVERY control tick, also before the MPC engages."""
        self.state = self.estimator.update(dt_s, imu)
        return self.state

    def _foot_rel_body_m(self) -> np.ndarray:
        return np.array([_v_m(p) for p in self.lc.foot_positions_body()])

    def _foot_world(self, s0: State) -> np.ndarray:
        """Measured foot positions, world frame (4, 3) [m]."""
        R = rot_from_rpy(np.array([s0.roll, s0.pitch, s0.yaw]))
        return np.array([s0.pos + R @ _v_m(p) for p in self.lc.foot_positions_body()])

    # ------------------------------------------------------------------
    def update(self, dt_s: float) -> Optional[MPCResult]:
        """MPC tick; solves from the latest estimate() every solve_period, and immediately on any
        contact change (liftoff / touchdown)."""
        self._t_since += dt_s
        self._t_engaged += dt_s
        self._t += dt_s
        self._dt = dt_s

        # mode machine first, so a gait started at the end of PUSH lifts its first foot this tick
        self._update_mode(dt_s)

        # contact state + swing references every tick. The scheduler gives the nominal timing, the
        # measured contact gates the landings; sched.stance is the effective mask from here on.
        self._track_contact(dt_s)
        self.sched.update(dt_s, landing_ok=self._landing_ok)
        self._holding = bool(self.sched.awaiting.any())
        self.lc.set_contact(self.sched.stance)
        self._update_swing()
        self._update_stance_legs()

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
        contact = self._contact_horizon()
        self._announce_targets(s0, contact)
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

    # ------------------------------------------------------------------ mode machine
    def _v_goal_w(self) -> np.ndarray:
        """Commanded velocity in the world frame (zero when stopped)."""
        if not self.moving:
            return np.zeros(2)
        yaw = self.state.yaw if self.yaw_des is None else self.yaw_des
        return rot_z(yaw)[:2, :2] @ self.vel_cmd

    def _update_mode(self, dt: float) -> None:
        v_goal = self._v_goal_w()
        sch = self.sched

        if self.mode == Mode.STAND:
            ready = (self._t_engaged >= self.ramp_s and self.yaw_des is not None
                     and self._hold_xy is not None and sch.gait.name == "stand"
                     and not sch.is_stopping and sch.stance.all())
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
            v_tgt = np.zeros(2) if self._holding else v_goal
            dv = v_tgt - self._v_ref
            n = float(np.linalg.norm(dv))
            step = self._walk_acc * dt
            self._v_ref = v_tgt.copy() if n <= step else self._v_ref + dv / n * step
            self._ref_xy = self._ref_xy + self._v_ref * dt
            # governor: never let the reference run away from the body (the stance springs and the
            # foot placement are all relative to it; a body that lags only gets a bounded error)
            lag = self._ref_xy - self.state.pos[:2]
            self.ref_lag = float(np.linalg.norm(lag))
            if self.ref_lag > self._ref_lag_max:
                self._ref_xy = self.state.pos[:2] + lag * (self._ref_lag_max / self.ref_lag)
            self._hold_xy = self._ref_xy.copy()

            if self.moving:                              # gait speed follows the command (latched at phase wrap)
                sch.set_period(self._gait_period())
            if self.moving and sch.is_stopping:          # new command while stopping: keep walking
                sch.set_gait(self._walk_gait)
            elif not self.moving and not sch.is_stopping and sch.gait.name != "stand":
                sch.set_gait("stand")                    # swings finish, then the scheduler -> stand
            # TODO(TAIL): ramp down / settle before returning to STAND
            if sch.gait.name == "stand" and sch.stance.all():
                self._v_ref = np.zeros(2)
                self.mode = Mode.STAND

        # foot placement follows the command while a walk is on (or about to start)
        self.swing.vel_cmd = v_goal.copy() if self.mode in (Mode.PUSH, Mode.WALK) else np.zeros(2)

    def _gait_period(self) -> float:
        """Walk-gait period for the commanded speed. A foot is in stance for T_st = duty*period
        and the body moves v*T_st over that time, so a nominal stride of step_length_m needs
        T_st = step_length / |v|: faster command -> shorter period. Clamped to period_range_s (if
        clamped the stride becomes v*T_st, which Raibert foot placement follows automatically)."""
        g = self.sched.gaits[self._walk_gait]
        speed = float(np.linalg.norm(self._v_goal_w()))
        if speed < self._v_eps:
            return self.sched.period_s if self.sched.gait.name == self._walk_gait else g.period_s
        return float(np.clip(self.swing.cfg.step_length_m / speed / g.duty, *self._period_range))

    def _walk_period(self) -> float:
        """Period the MPC preview / announced swings should assume."""
        return self.sched.period_s if self.sched.gait.name == self._walk_gait else self._gait_period()

    def _begin_push(self, v_w: np.ndarray) -> None:
        g = self.sched.gaits[self._walk_gait]
        T_swing = (1.0 - g.duty) * self._gait_period()
        horizon_s = self.mpc.N * self.mpc.cfg.dt
        if horizon_s < self._push_s + T_swing:
            warnings.warn(f"MPC horizon {horizon_s:.2f}s < push+swing "
                          f"{self._push_s + T_swing:.2f}s: "
                          "the MPC will not see the first landing")
        self.stance.shift = np.zeros(2)                  # reference is measured from the hold point
        self._base_xy = self._hold_xy.copy()
        # long hold: PUSH ends on its own clock (push_s), the ramp-down part is never used
        self.stance.begin(v_w, self._push_s, 10.0, 1e-3)
        self._planned[:] = False
        self.mode = Mode.PUSH

    def _end_push(self) -> None:
        """Hand the CoM reference from the StancePlanner ramp to the walking reference and start
        the gait (first liftoff happens in this tick's scheduler update)."""
        pos, vel, _ = self.stance.profile(self.stance.t)
        self._ref_xy = self._base_xy + pos
        self._v_ref = vel.copy()
        self._hold_xy = self._ref_xy.copy()
        self.stance.active = False
        self.stance.v_cmd = np.zeros(2)
        self.stance.shift = np.zeros(2)
        self._anchor_w = self._foot_world(self.state)
        self.sched.set_period(self._gait_period())
        self.sched.set_gait(self._walk_gait)
        self.mode = Mode.WALK

    def _update_stance_legs(self) -> None:
        """Stance-leg nominal shift + feed-forward push (PUSH only; in WALK the MPC force has the
        full ramp and the stance nominal is not used)."""
        if self.mode == Mode.PUSH:
            self.lc.set_com_shift(self.stance.shift)
            self.lc.set_stance_push(self.stance.push_forces(self.sched.stance, self.mpc.cfg.mass))
        else:
            self.lc.set_com_shift(np.zeros(2))
            self.lc.set_stance_push(np.zeros((NUM_LEGS, 3)))
        if self.mode == Mode.WALK:
            self.lc.set_walk_ref(self._ref_xy, self._v_ref, self._anchor_w)
        else:
            self.lc.clear_walk_ref()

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
                pos, vel, _ = self.stance.profile(t)
                return self._base_xy + pos, vel
            pos, vel, _ = self.stance.profile(self._push_s)
            return self._extrap(self._base_xy + pos, vel, self._v_goal_w(), self._walk_acc, t - self._push_s)
        if self.mode == Mode.WALK:
            v_goal = np.zeros(2) if self._holding else self._v_goal_w()
            return self._extrap(self._ref_xy, self._v_ref, v_goal, self._walk_acc, t_ahead)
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
            return self.sched.contact_horizon(N, dt)
        g = self.sched.gaits[self._walk_gait]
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

    def _plan_swing(self, i: int, foot_w: np.ndarray, s0: State, T_sw: float, T_st: float,
                    t_td: float, announce: bool = False) -> None:
        """Plan leg i's swing (start, Raibert target, ground z). t_td = time until touchdown. With
        announce=True the leg is still in stance: only the target is stored (swing stays inactive)
        so the MPC can see the landing; the real plan is redone at liftoff."""
        yaw = s0.yaw if self.yaw_des is None else self.yaw_des
        Rz2 = rot_z(yaw)[:2, :2]
        if self.mode in (Mode.PUSH, Mode.WALK):
            com_pred = self._com_ref(t_td)[0]            # hip at touchdown: predicted CoM reference
        else:
            com_pred = s0.pos[:2] + s0.linear_vel[:2] * t_td
        others = [j for j in np.flatnonzero(self.sched.stance) if j != i]
        z_g = float(foot_w[others, 2].mean()) if others else float(foot_w[i, 2])
        hip_xy = com_pred + Rz2 @ self.lc.nominal_foot_body_m(i)[:2]

        # target slightly below the ground estimate: the foot arrives with a little force instead
        # of hovering at zero force where the contact detector flickers
        self.swing.begin(i, foot_w[i], hip_xy, s0.linear_vel[:2], z_g - self.td_cfg.overshoot_m, T_sw, T_st)
        if announce:
            self.swing.active[i] = False
        self._planned[i] = True

    def _announce_targets(self, s0: State, contact: List[List[bool]]) -> None:
        """For every leg that is down now but will swing and land inside the MPC horizon (this
        includes the push, when the foot is still down), store its landing target. Re-done every
        solve so it follows the current command."""
        g = self.sched.gaits[self._walk_gait]
        period = self._walk_period()
        T_sw, T_st = (1.0 - g.duty) * period, g.duty * period
        dt = self.mpc.cfg.dt
        foot_w = self._foot_world(s0)
        for i in range(NUM_LEGS):
            if not self.sched.stance[i]:                 # already swinging: planned at liftoff
                continue
            left = False
            for k in range(self.mpc.N):
                if not contact[k][i]:
                    left = True
                elif left:
                    self._plan_swing(i, foot_w, s0, T_sw, T_st, t_td=k * dt, announce=True)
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
                    if self.verbose_td:
                        print(f"[td] leg {i}: no contact {c.timeout_s*1e3:.0f} ms after the scheduled "
                              f"touchdown -> retry {self._retries[i]}/{c.max_retries}")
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

    def _log_touchdown(self, i: int) -> None:
        n = max(self._err_n[i], 1.0)
        rec = TouchdownRecord(
            leg=int(i), t_liftoff=float(self._t_liftoff[i]), t_sched_td=float(self._t_sched_td[i]),
            t_first_contact=float(self._t - self._contact_t[i]) if self._meas is not None else float("nan"),
            t_confirmed=float(self._t), delay_s=float(self._t - self._t_sched_td[i]),
            normal_force_n=float(self._fn[i]), retries=int(self._retries[i]),
            swing_err_rms_m=float(np.sqrt(self._err_sq[i] / n)), swing_err_max_m=float(self._err_max[i]))
        self.td_log.append(rec)
        if self.verbose_td:
            print(f"[td] leg {i}: sched {rec.t_sched_td:.3f}s  confirmed {rec.t_confirmed:.3f}s  "
                  f"delay {rec.delay_s*1e3:+.0f} ms  F={rec.normal_force_n:.1f} N  retries={rec.retries}  "
                  f"swing err rms/max={rec.swing_err_rms_m*1e3:.1f}/{rec.swing_err_max_m*1e3:.1f} mm")

    def _update_swing(self) -> None:
        sch, s0 = self.sched, self.state
        foot_w = self._foot_world(s0)
        dt = self._dt                                    # control tick

        for i in np.flatnonzero(sch.touchdown):          # swing finished (contact confirmed)
            self._log_touchdown(int(i))
            self.swing.end(i)
            self._planned[i] = False
            self._anchor_w[i] = foot_w[i]
            self._td_state[i] = TD.NONE

        if sch.liftoff.any():                            # (re)plan the swing once, at liftoff
            g = sch.gait
            T_sw, T_st = sch.swing_time_s, g.duty * sch.period_s
            for i in np.flatnonzero(sch.liftoff):
                self._plan_swing(int(i), foot_w, s0, T_sw, T_st, t_td=T_sw)
                self._t_liftoff[i] = self._t
                self._t_sched_td[i] = self._t + T_sw
                self._retries[i] = 0
                self._err_sq[i] = self._err_n[i] = self._err_max[i] = 0.0

        p_ref, v_ref = foot_w.copy(), np.zeros((NUM_LEGS, 3))
        prog = sch.swing_progress()
        self.swing_err[:] = 0.0
        for i in np.flatnonzero(~sch.stance):
            if not self.swing.active[i]:
                continue
            if sch.awaiting[i]:
                p_ref[i], v_ref[i] = self._await_ref(int(i), dt, foot_w, s0)
            else:
                p_ref[i], v_ref[i] = self.swing.sample(i, prog[i])
            e = float(np.linalg.norm(p_ref[i] - foot_w[i]))
            self.swing_err[i] = e
            self._err_sq[i] += e * e
            self._err_n[i] += 1.0
            self._err_max[i] = max(self._err_max[i], e)
        self.lc.set_swing_refs(p_ref, v_ref)             # only used for legs that are in swing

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