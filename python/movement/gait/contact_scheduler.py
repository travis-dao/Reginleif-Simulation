"""Contact scheduler: per-leg stance/swing state machine + contact mask for the MPC horizon.

Gait timing is phase based. A global phase in [0, 1) advances at dt / period. Leg i has
    lp_i = (phase + offset_i) mod 1
and is in stance while lp_i < duty, in swing while lp_i >= duty.

Convention: at phase 0 no leg may be mid-swing (a swing may start exactly at phase 0). Gaits
are only ever started from "stand" (all feet down), so the start is always supported.

Gait speed:  set_period(T)  changes the cycle period (faster / slower gait). The new period is
latched at the next phase wrap (phase 0), where no leg is mid-swing, so swing durations never
change under a swing in progress. Starting from stand applies it immediately.
Gaits have no default period: set_period() must be called before the first gait is started.

Switching gaits:  set_gait(name)
    stand -> X : starts immediately at phase 0.
    X -> stand : "stopping": legs in swing finish their swing, legs in stance do not lift off
                 again. Once all four feet are down the gait becomes "stand".
    X -> Y     : goes through stand (stop X, then start Y).
    switch_gait(name) changes walk <-> run without stopping, at the next phase wrap.

Touchdown (mandatory):  update(dt, landing_ok)
    The schedule is nominal, the ground is not, so EVERY gait lands on measured contact. A swing leg
    only becomes stance once landing_ok[leg] is True (contact confirmed by the caller).
      early: contact confirmed after min_swing_frac of the swing while the schedule still says swing ->
             land now and resync the global phase so this leg's local phase is 0 (start of stance).
      late:  the schedule says land but there is no confirmed contact -> the leg stays in swing and is
             flagged in `late`. For up to max_late_s the phase keeps running (the leg keeps reaching down,
             see TouchdownMonitor.reference). Past that the WHOLE scheduler parks: phase and stance are
             frozen, `awaiting[leg]` is True, no liftoff is emitted, until contact is confirmed (or the
             retry logic re-places the foot). There is no "granted anyway" path.
      max_late_s = 0 parks at the first late tick; use it for gaits where the next liftoff coincides with
      this touchdown (walk). landing_ok=None means there is no contact sensor: nominal timing is trusted.
    `stance` is therefore always the EFFECTIVE contact state.

Usage (every control tick):
    sched.update(dt, landing_ok)                # landing_ok optional: None = trust the nominal timing
    sched.stance                                # (4,) bool, current contact
    sched.contact_horizon(N, mpc_dt)            # N x 4 bool list -> MPCProblem.contact
"""

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import *

FL, FR, BR, BL = range(4)


@dataclass(frozen=True)
class GaitParams:
    name: str
    duty: float                        # stance fraction of the cycle, per leg
    offsets: Tuple[float, float, float, float]   # phase offsets (FL, FR, BR, BL)
    trust_s: float = 0.05              # estimator: foot trust ramp after touchdown [s]
    min_swing_frac: float = 0.8        # contact before this fraction of the swing is ignored (liftoff scuffing); match XY_DONE
    max_late_s: float = 0.0            # how long the phase may keep running while a leg is late before the scheduler parks (0 = park at once)
    once: bool = False                 # one cycle only: every leg swings once, then the gait stops


def sequential_offsets(duty: float) -> Tuple[float, float, float, float]:
    """Phase offsets (FL, FR, BR, BL) for a walk-order gait with the legs a quarter cycle apart, chosen so
    that FL lifts off exactly at phase 0. duty=0.75 gives (0.75, 0.25, 0.5, 0.0), the walk table below."""
    return (duty % 1.0, (duty - 0.50) % 1.0, (duty - 0.25) % 1.0, (duty - 0.75) % 1.0)

def skewed_offsets(duty: float, guard: float = 0.0):
    """Offsets (FL, FR, BR, BL). Lift order FL, BR, FR, BL; each pair is diagonal.
    guard > 0 shrinks the skew to leave a short 3-feet-down gap between pairs."""
    r = lambda x: round(x, 6) % 1.0           # avoid -1e-17 wrapping to ~1.0
    return (r(duty), r(duty - 0.5), r(0.5 + guard), r(guard))


def min_feet_down(gait: GaitParams, n: int = 720) -> int:
    """Fewest feet on the ground at any phase of the gait (sampled mid-bin, so edges don't matter).
    With quarter-cycle spacing this is floor(4 * duty): 3 at 0.75, 2 for duty in [0.5, 0.75), 1 below 0.5."""
    off = np.asarray(gait.offsets)
    return int(min((((p + off) % 1.0) < gait.duty).sum() for p in (np.arange(n) + 0.5) / n))

def blend_gait(target: GaitParams, duty: float, walk_late_s: float) -> GaitParams:
    duty = round(duty, 6)
    a = (0.75 - duty) / (0.75 - target.duty)     # 0 = walk timing, 1 = run
    return replace(target, duty=duty, offsets=sequential_offsets(duty), max_late_s=(1 - a) * walk_late_s + a * target.max_late_s)

STAND_PERIOD_S = 1.0   # any positive value

GAITS: Dict[str, GaitParams] = {
    "stand": GaitParams("stand", 1.0, (0.0, 0.0, 0.0, 0.0)),
    "walk": GaitParams("walk", WALK_DUTY, (0.75, 0.25, 0.5, 0.0), trust_s=0.05, max_late_s=0.05),
    # "run": GaitParams("run", RUN_DUTY, skewed_offsets(RUN_DUTY, guard=0.01), trust_s=0.03, max_late_s=0.08),
    "run": GaitParams("run", RUN_DUTY, sequential_offsets(RUN_DUTY), trust_s=0.03, max_late_s=0.08),
}

# recenter: walk timing, one cycle. left = FL, BL, BR, FR; right = FR, BR, BL, FL (default first leg; see first_leg)
GAITS["recenter_l"] = replace(GAITS["walk"], name="recenter_l", offsets=(0.75, 0.0, 0.25, 0.5), once=True)
GAITS["recenter_r"] = replace(GAITS["walk"], name="recenter_r", offsets=(0.0, 0.75, 0.5, 0.25), once=True)

# turn in place: walk timing, repeats until stopped. left = FL, BL, BR, FR; right = FR, BR, BL, FL
GAITS["turn_l"] = replace(GAITS["walk"], name="turn_l", duty=TURN_DUTY, offsets=(0.75, 0.0, 0.25, 0.5))
GAITS["turn_r"] = replace(GAITS["walk"], name="turn_r", duty=TURN_DUTY, offsets=(0.0, 0.75, 0.5, 0.25))


class ContactScheduler:
    def __init__(self, gait: str = "stand", gaits: Optional[Dict[str, GaitParams]] = None):
        self.gaits = dict(gaits or GAITS)             # copy the given gait table (or the defaults) so the caller's dict isn't modified
        self.gait = self.gaits[gait]                  # currently active gait
        self.phase = 0.0                              # global gait phase in [0, 1)
        self.stance = np.ones(4, dtype=bool)          # current contact state
        self.t_in_state = np.full(4, 1e9)             # time since the last transition [s]
        self.liftoff = np.zeros(4, dtype=bool)        # liftoff event flags, valid for the last update()
        self.touchdown = np.zeros(4, dtype=bool)      # touchdown event flags, valid for the last update()
        self.awaiting = np.zeros(4, dtype=bool)       # late legs past max_late_s: the scheduler is parked on them
        self._stopping = False                        # WALK -> STAND
        self._pending: Optional[str] = None           # gait to start once the stop completes (None = just stand)
        self._period = STAND_PERIOD_S                 # period in use [s]
        self._period_cmd: Optional[float] = None      # requested period, latched at phase wrap
        self._delay = 0.0                             # remaining start delay [s]; all legs stay in stance until it runs out
        self.late = np.zeros(4, dtype=bool)           # legs past their scheduled touchdown without confirmed contact (includes parked legs)
        self._skip = np.zeros(4, dtype=bool)          # legs that sit out their first (partial) swing when a gait starts mid-cycle
        self._t_late = np.zeros(4)                    # how long each has been late [s]
        self.duty_cmd = 0.75
        self._next_gait: Optional[str] = None         # in-motion switch, applied at phase wrap
        self._lifted = np.zeros(4, dtype=bool)        # legs that have lifted since the gait started
        self._held = np.zeros(4, dtype=bool)          # legs that stay planted for the whole gait

    # ------------------------------------------------------------------ commands
    def set_gait(self, name: str, delay_s: float = 0.0, first_leg: Optional[int] = None,
                 legs: Optional[np.ndarray] = None) -> None:
        """first_leg: leg that lifts first (same cyclic order). legs: (4,) bool, which legs may lift
        (None = all). Both apply only when starting from stand; use legs with one-shot gaits."""
        if name not in self.gaits:                    # reject unknown gait names
            raise KeyError(f"unknown gait '{name}', have {list(self.gaits)}")
        
        if name == self.gait.name:                    # re-request of the running gait cancels a stop
            self._stopping = False
            self._pending = None
        elif self.gait.name == "stand":               # standing -> anything: start right away
            self._start(name, delay_s, first_leg, legs)
        else:                                         # walking -> a different gait: must pass through stand
            self._stopping = True                     # begin the controlled stop
            self._pending = None if name == "stand" else name   # remember the follow-up gait unless the target is just stand

    def switch_gait(self, name: str) -> None:
        """Change between moving gaits without stopping (latched at the next phase wrap). Only for gaits
        with matching footfall order, e.g. walk <-> run."""
        if name not in self.gaits or name == "stand":
            raise KeyError(f"cannot switch to gait '{name}'")
        if self.is_walking and not self._stopping:
            self._next_gait = name if name != self.gait.name else None

    def set_period(self, period_s: float) -> None:
        """Request a new cycle period for the walking gait (applied at the next phase wrap)."""
        self._period_cmd = max(float(period_s), 1e-3)

    @property
    def period_s(self) -> float:
        return self._period

    @property
    def swing_time_s(self) -> float:
        return (1.0 - self.gait.duty) * self._period

    @property
    def is_stopping(self) -> bool:
        return self._stopping

    @property
    def start_in_s(self) -> float:
        return self._delay

    @property
    def is_walking(self) -> bool:
        return self.gait.name != "stand"

    @property
    def is_standing(self) -> bool:
        return self.gait.name == "stand"

    # ------------------------------------------------------------------ tick
    def update(self, dt: float, landing_ok: Optional[np.ndarray] = None) -> np.ndarray:
        if self._delay > 0.0:
            used = min(self._delay, dt)               # consume as much of this tick as the delay needs
            self._delay -= used                       # reduce the remaining delay
            self.t_in_state += used
            dt -= used                                # leftover time advances the gait
            if dt <= 1e-12:                           # still waiting: no events, all stance
                self.liftoff[:] = False
                self.touchdown[:] = False
                self.awaiting[:] = False
                self.late[:] = False
                return self.stance                    # all feet stay down

        prev = self.phase
        phase = (prev + dt / self._period) % 1.0
        new = self._stance_mask(phase)                # nominal stance mask for the new phase

        late = np.zeros(4, dtype=bool)
        parked = np.zeros(4, dtype=bool)
        if landing_ok is not None:                    # None = no contact sensor: trust the timing
            new, phase, late, parked = self._event_touchdown(new, phase, np.asarray(landing_ok, dtype=bool), dt)
        self.late = late

        period = self._period
        if phase < prev and self._period_cmd is not None and self.gait.name != "stand":
            period = self._period_cmd                 # latch the new period at phase wrap

        if parked.any():                              # a leg is late too long: freeze everything
            self.liftoff = np.zeros(4, dtype=bool)
            self.touchdown = np.zeros(4, dtype=bool)
            self.t_in_state += dt
            self.awaiting = parked
            return self.stance                        # phase/stance are not committed

        self.awaiting = np.zeros(4, dtype=bool)

        # commit
        self.phase, self._period = phase, period

        # walk <-> run switch and blend: change gait, duty and offsets only at phase wrap
        if phase < prev and self.is_walking and not self._stopping:
            target = self.gaits[self._next_gait or self.gait.name]   # unblended gait from the table
            self._next_gait = None
            self.gait = self._blended(target)

        self._skip &= ~self._desired(phase)           # a skipping leg rejoins once its stance begins

        self.liftoff = self.stance & ~new
        self.touchdown = ~self.stance & new
        changed = self.liftoff | self.touchdown
        self.t_in_state = np.where(changed, 0.0, self.t_in_state + dt)
        self.stance = new

        self._lifted |= self.liftoff
        if self.gait.once and (self._lifted | self._held).all():   # last moving leg is in the air: let it land, lift nothing else
            self._stopping = True

        if self._stopping and self.stance.all():      # stop finished: all four feet down
            queued = self._pending
            self._stopping, self._pending = False, None
            self.gait, self.phase = self.gaits["stand"], 0.0
            self._skip[:] = False
            self._held[:] = False
            self._t_late[:] = 0.0
            self._period = STAND_PERIOD_S             # keep _period_cmd: a queued gait needs it
            if queued is not None:                    # X -> Y: start the queued gait
                self._start(queued)
        return self.stance
    # ------------------------------------------------------------------ queries
    def swing_progress(self) -> np.ndarray:
        """0 for stance legs, 0..1 through the swing for swing legs (for the swing trajectory)."""
        T_swing = max((1.0 - self.gait.duty) * self._period, 1e-6)
        progress = np.clip(self.t_in_state / T_swing, 0.0, 1.0)
        return np.where(self.stance, 0.0, progress)

    def contact_horizon(self, n: int, dt: float) -> List[List[bool]]:
        """Contact mask for MPC steps 0..n-1; step k is sampled at the start of its interval, t + k dt.
        Step 0 therefore equals the current contact state."""
        gait = self.gait
        offset = np.asarray(gait.offsets)             # per-leg phase offsets as an array
        curr_local_phase = (self.phase + offset) % 1.0
        out = []                                      # result: one [FL, FR, BR, BL] row per MPC step
        skip = self._skip.copy()                      # legs still sitting out their first swing

        t_wrap = (1.0 - self.phase) * self._period
        next_gait, next_period = gait, self._period
        if self.is_walking:
            next_gait = self._blended(self.gaits[self._next_gait or gait.name])
            if self._period_cmd is not None:
                next_period = self._period_cmd

        for k in range(n):
            tau = k * dt
            if tau < self._delay:                     # step falls inside the start delay -> all feet down
                out.append([True] * 4)
                continue

            tau_eff = tau - self._delay
            if self._stopping:                        # winding down: predicted swings only finish, none start
                remaining = np.where(curr_local_phase >= gait.duty, (1.0 - curr_local_phase) * self._period, 0.0)
                swing = (~self.stance) & (tau_eff < remaining)   # leg is in swing now and its swing hasn't ended by tau_eff
                stance = ~swing                       # everything else is in stance
            else:                                     # normal gait
                if tau_eff < t_wrap:
                    g, ph = gait, self.phase + tau_eff / self._period
                else:
                    g, ph = next_gait, (tau_eff - t_wrap) / next_period
                nominal = ((ph + np.asarray(g.offsets)) % 1.0) < g.duty
                if gait.once and tau_eff >= t_wrap - 1e-9:# one-shot gait: nothing lifts after the first cycle
                    nominal = np.ones(4, dtype=bool)
                stance = nominal | skip | self._held
                skip = skip & ~nominal
            if self.late.any():
                grace_left = np.maximum(self.gait.max_late_s - self._t_late, 0.0)
                stance = stance & ~(self.late & (tau <= grace_left))
            out.append([bool(s) for s in stance])     # convert numpy bools to plain Python bools
        return out                                    # N x 4 list of bools

    # ------------------------------------------------------------------ internals
    def _stance_mask(self, phase: float) -> np.ndarray:
        """Nominal stance mask for `phase`, honoring skip and stopping."""
        desired = self._desired(phase) | self._skip | self._held
        if self._stopping:                            # finish swings in progress, never start a new one
            return ~((~self.stance) & (~desired))
        return desired

    def _event_touchdown(self, new: np.ndarray, phase: float, ok: np.ndarray, dt: float):
        """Contact decides every landing. Returns (new, phase, late, parked).
        early: contact confirmed after min_swing_frac of the swing while the schedule still says swing ->
               land now; resync the phase so this leg's local phase is 0 (while stopping: just land).
        late:  the schedule says land but there is no confirmed contact -> the leg stays in swing (`late`).
               Once it has been late for more than max_late_s it is `parked`: the caller freezes the schedule."""
        g = self.gait
        off = np.asarray(g.offsets)
        swing_now = ~self.stance

        t_sw = max((1.0 - g.duty) * self._period, 1e-6)
        early = swing_now & ~new & ok & (self.t_in_state >= g.min_swing_frac * t_sw)
        if early.any():
            if self._stopping:
                new = new | early
            else:
                j = int(np.flatnonzero(early)[0])
                phase = float((-off[j]) % 1.0)
                new = self._stance_mask(phase)

        pending = swing_now & new & ~ok
        self._t_late = np.where(pending, self._t_late + dt, 0.0)
        parked = pending & (self._t_late > g.max_late_s)
        return new & ~pending, phase, pending, parked

    def _desired(self, phase: float) -> np.ndarray:
        return ((phase + np.asarray(self.gait.offsets)) % 1.0) < self.gait.duty   # nominal stance mask: local phase below duty = stance

    def _start(self, name: str, delay_s: float = 0.0, first_leg: Optional[int] = None,
               legs: Optional[np.ndarray] = None) -> None:
        g = self.gaits[name]
        if first_leg is not None or legs is not None:
            g = self._reordered(g, first_leg, legs)
        if min_feet_down(g) < 1:
            raise ValueError(f"gait '{name}' has instants with no foot down; flight phases are not supported")
        if self._period_cmd is None:
            raise ValueError("call set_period() before starting a gait")
        self.gait = g                                 # activate the new gait
        self.phase = 0.0                              # always start at phase 0
        # legs the schedule has mid-swing at phase 0 (duty < 0.75 puts some there) stay down until their first
        # nominal stance; the gait runs from 4 feet down without a transition gait
        self._skip = (np.asarray(g.offsets) % 1.0) > g.duty + 1e-9
        self._delay = max(float(delay_s), 0.0)        # optional start delay, never negative
        self._period = self._period_cmd
        self._stopping, self._pending = False, None   # clear any stop state
        self._next_gait = None
        self._t_late[:] = 0.0
        self._lifted[:] = False
        self._held = np.zeros(4, dtype=bool) if legs is None else ~np.asarray(legs, dtype=bool)

        self.gait = self._blended(g)

    def _reordered(self, g: GaitParams, first_leg: Optional[int], legs: Optional[np.ndarray]) -> GaitParams:
        """Same footfall order as g, starting at first_leg, with the moving legs in back-to-back swing
        slots (no gaps for planted legs). Planted legs get the unused slots at the end."""
        lift = [(g.duty - o) % 1.0 for o in g.offsets]          # phase at which each leg lifts in g
        start = 0.0 if first_leg is None else lift[first_leg]
        moves = np.ones(4, dtype=bool) if legs is None else np.asarray(legs, dtype=bool)
        order = sorted(range(4), key=lambda i: (not moves[i], round(lift[i] - start, 6) % 1.0))
        offsets = [0.0] * 4
        for slot, i in enumerate(order):
            offsets[i] = round(g.duty - slot * (1.0 - g.duty), 6) % 1.0
        return replace(g, offsets=tuple(offsets))

    def _blended(self, target: GaitParams) -> GaitParams:
        if target.duty >= 0.75:
            return target
        duty = float(np.clip(self.duty_cmd, target.duty, 0.75))
        return blend_gait(target, duty, self.gaits["walk"].max_late_s)