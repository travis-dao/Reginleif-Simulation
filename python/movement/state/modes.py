from enum import IntEnum
from typing import Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..core import Core, Tick

from ..trajectory.hop import HopPhase   # only needed if you want to inspect phases here
from ..util.const import EPSILON
from ..config import WALK_DUTY, WALK_SWING_S, TURN_DUTY, TURN_SWING_S

RECENTER_DEADBAND_RAD = np.deg2rad(1.0)   # smaller look angles are ignored


class Mode(IntEnum):
    STAND = 0
    START = 1       # fixed delay to hint MPC
    WALK = 2
    JUMP = 3
    RECENTER = 4    # step the feet around to the body heading
    TURN = 5        # rotate body and legs in place


class ModeState:
    """One movement mode. update() returns the next Mode to switch to, or None to stay."""
    mode: Mode
    tracks_command = False      # foot placement follows the velocity command

    def enter(self, core: "Core", tick: "Tick") -> None: ...
    def exit(self, core: "Core", tick: "Tick") -> None: ...
    def update(self, core: "Core", tick: "Tick") -> Optional[Mode]: return None
    def apply(self, core, cmd) -> None: ...      # post-publish LegCommand override hook

    def predict_com(self, core: "Core", tick: "Tick", t_ahead: float) -> np.ndarray:
        return tick.s0.pos[:2] + tick.s0.linear_vel[:2] * t_ahead     # constant velocity

    def walk_ref(self, core: "Core") -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return None


class StandMode(ModeState):
    mode = Mode.STAND

    def enter(self, core, tick):
        core.motion_cmd.set_anchor(tick.motion.yaw)
        core.feet_yaw = tick.motion.yaw        # feet now line up with this heading

    def update(self, core, tick):
        sch = core.scheduler
        ready = core.t_engaged >= core.ramp_s and sch.is_standing and not sch.is_stopping and sch.stance.all()
        if not ready:
            return None
        if core.hop_pending:
            return Mode.JUMP
        if core.recenter_pending:
            if abs(tick.motion.yaw_rate) > EPSILON:     # still turning: stay in STAND until the heading stops moving
                return None
            core.recenter_pending = False
            if abs(core.look_angle) > RECENTER_DEADBAND_RAD:
                return Mode.RECENTER
        if core.motion_cmd.turn_request and np.linalg.norm(tick.motion.vel_heading) <= EPSILON:
            return Mode.TURN
        return Mode.START if np.linalg.norm(tick.motion.vel_heading) > EPSILON else None


class StartMode(ModeState):
    mode = Mode.START
    tracks_command = True      # first swing targets already follow the command

    def enter(self, core, tick):
        core.com.begin_delay()
        core.gait.start_walk(tick.motion.gait_speed, delay_s=core.start_delay_s)
        core.feet.clear_planned()

    def update(self, core, tick):
        if core.hop_pending and abs(core.body_cmd.z_ref - core.body_cmd.z_cmd) < 1e-3:
            return Mode.JUMP
        return Mode.WALK if core.scheduler.start_in_s <= tick.dt else None

    def exit(self, core, tick):
        core.com.begin_walk()

    def predict_com(self, core, tick, t_ahead):
        lag_vec = core.com.ref_xy - (tick.s0.pos[:2] - core._lean_p)
        return core.com_at(tick, t_ahead)[0] - lag_vec


class WalkMode(ModeState):
    mode = Mode.WALK
    tracks_command = True

    def enter(self, core, tick):
        core.feet.set_anchor(tick.foot_w)

    def update(self, core, tick):
        core.com.step_walk(tick.dt, tick.motion.v_world, core.holding, tick.s0.pos[:2] - core._lean_p)
        core.gait.update(tick.motion.moving, tick.motion.gait_speed)
        sch = core.scheduler
        return Mode.STAND if (sch.is_standing and sch.stance.all()) else None

    def exit(self, core, tick):
        core._lean = 0.0
        core.com.stop()

    def predict_com(self, core, tick, t_ahead):
        lag_vec = core.com.ref_xy - (tick.s0.pos[:2] - core._lean_p)
        return core.com_at(tick, t_ahead)[0] - lag_vec

    def walk_ref(self, core):
        return (core.com.ref_xy.copy(), core.com.v_ref.copy(), core.feet.anchor_w.copy())

class JumpMode(ModeState):
    mode = Mode.JUMP

    def enter(self, core, tick):
        core.hop_pending = False
        core.hop.begin(core.body_cmd, core.lc.mass_kg, 1.2 * core.mpc.cfg.f_max,
                tick.foot_w - tick.s0.pos, core.hop_push_g,
                push_xy=core.hop_push_xy, yaw=tick.s0.yaw)

    def update(self, core, tick):
        sensor = core.touchdown.detector is not None
        contact = core.touchdown.contact if sensor else None
        core.hop.update(tick.dt, tick.s0, tick.foot_w - tick.s0.pos, contact)
        return Mode.STAND if core.hop.done else None

    def exit(self, core, tick):
        core.engage()                      # restart the MPC force ramp from the landing pose

    def apply(self, core, cmd):
        core.hop.apply(cmd, core.lc, core.state)

class RecenterMode(ModeState):
    mode = Mode.RECENTER
    TIE_TOL_M = 0.010      # foot errors this close to the largest count as a tie; tune
    SKIP_TOL_M = 0.040     # feet closer to neutral than this stay planted (same as TurnMode.PLACE_TOL_M)

    def _foot_err(self, core, tick):
        """(4,) distance of each foot from neutral for the current heading [m]."""
        c, s = np.cos(tick.motion.yaw), np.sin(tick.motion.yaw)
        R = np.array([[c, -s], [s, c]])
        nom = np.array([core.lc.nominal_foot_body_m(i)[:2] for i in range(4)])
        return np.linalg.norm(tick.foot_w[:, :2] - (core.com.ref_xy + nom @ R.T), axis=1)

    def _first_leg(self, err, default):
        """Leg with the largest error; ties go to default."""
        worst = np.flatnonzero(err >= err.max() - self.TIE_TOL_M)
        return default if default in worst else int(worst[0])

    def enter(self, core, tick):
        name = "recenter_l" if core.look_angle > 0 else "recenter_r"    # +yaw = left
        core.feet.clear_planned()
        core.scheduler.set_period(WALK_SWING_S / (1.0 - WALK_DUTY))     # walk period (1.2 s)
        err = self._foot_err(core, tick)
        legs = err >= self.SKIP_TOL_M
        first = self._first_leg(err, default=0 if name == "recenter_l" else 1)
        print(f"recenter foot err [mm]: {np.round(err * 1000)}, lifting: {legs}")    # remove after tuning
        core.scheduler.set_gait(name, delay_s=core.start_delay_s,       # delay lets the MPC see the first liftoff
                                first_leg=first, legs=legs)

    def update(self, core, tick):
        sch = core.scheduler
        return Mode.STAND if (sch.is_standing and sch.stance.all()) else None

    def predict_com(self, core, tick, t_ahead):
        return core.com.ref_xy.copy()      # body stays on the hold point, so feet land around it


class TurnMode(ModeState):
    mode = Mode.TURN
    PLACE_TOL_M = 0.040      # max foot error before a recenter cycle is needed; tune

    def enter(self, core, tick):
        core.feet.set_anchor(tick.foot_w)
        core.feet.clear_planned()
        self._start(core, core.motion_cmd.turn_request)

    def _start(self, core, direction):
        self.dir = direction
        core.scheduler.set_period(TURN_SWING_S / (1.0 - TURN_DUTY))
        core.scheduler.set_gait("turn_l" if direction > 0 else "turn_r", delay_s=core.start_delay_s)

    def _placed(self, core, tick):
        """True if every planted foot is near neutral for the current heading."""
        c, s = np.cos(tick.motion.yaw), np.sin(tick.motion.yaw)
        R = np.array([[c, -s], [s, c]])
        nom = np.array([core.lc.nominal_foot_body_m(i)[:2] for i in range(4)])
        want = core.com.ref_xy + nom @ R.T
        err = np.linalg.norm(core.feet.anchor_w[:, :2] - want, axis=1)
        print(f"turn stop foot err [mm]: {np.round(err * 1000)}")    # remove after tuning
        return err.max() < self.PLACE_TOL_M

    def update(self, core, tick):
        # drag the hold point along with the body (never more than max_lag away), so feet land around the body
        core.com.step_walk(tick.dt, np.zeros(2), core.holding, tick.s0.pos[:2])
        sch = core.scheduler
        d = core.motion_cmd.turn_dir
        turning = d != 0 or abs(tick.motion.yaw_rate) > EPSILON

        if sch.is_standing and sch.stance.all():
            if turning:                             # reversed or pushed again
                self._start(core, d or self.dir)
                return None
            return Mode.STAND if self._placed(core, tick) else Mode.RECENTER

        reversing = d != 0 and d != self.dir
        if reversing or not turning:
            if not sch.is_stopping:
                sch.set_gait("stand")               # airborne legs land, nothing else lifts
        elif sch.is_stopping:
            sch.set_gait(sch.gait.name)             # pushed again while stopping: carry on
        return None

    def predict_com(self, core, tick, t_ahead):
        return core.com.ref_xy.copy()

    def walk_ref(self, core):                       # same stance law as walking, with zero velocity
        return (core.com.ref_xy.copy(), np.zeros(2), core.feet.anchor_w.copy())

def make_modes():
    return {m.mode: m for m in (StandMode(), StartMode(), WalkMode(), JumpMode(), RecenterMode(), TurnMode())}