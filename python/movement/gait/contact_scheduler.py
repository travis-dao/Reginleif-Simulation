"""Contact scheduler: per-leg stance/swing state machine + contact mask for the MPC horizon.

Gait timing is phase based. A global phase in [0, 1) advances at dt / period. Leg i has
    lp_i = (phase + offset_i) mod 1
and is in stance while lp_i < duty, in swing while lp_i >= duty.

Convention: at phase 0 no leg may be mid-swing (a swing may start exactly at phase 0). Gaits
are only ever started from "stand" (all feet down), so the start is always supported.

Gait speed:  set_period(T)  changes the cycle period (faster / slower gait). The new period is
latched at the next phase wrap (phase 0), where no leg is mid-swing, so swing durations never
change under a swing in progress. Starting from stand applies it immediately.

Switching gaits:  set_gait(name)
    stand -> X : starts immediately at phase 0.
    X -> stand : "stopping": legs in swing finish their swing, legs in stance do not lift off
                 again. Once all four feet are down the gait becomes "stand".
    X -> Y     : goes through stand (stop X, then start Y).

Touchdown gate:  update(dt, landing_ok)
    The schedule is nominal, the ground is not. A swing leg that is due to land this tick is only
    allowed to land if landing_ok[leg] is True (measured contact, confirmed by the caller). If not,
    the WHOLE scheduler freezes with that leg parked at the very end of its swing: no touchdown event, 
    stance[leg] stays False, and the next leg in the sequence does not lift off. `awaiting[leg]` is 
    True while a leg is parked. When the caller confirms contact, the next update() runs normally and 
    emits the touchdown (and any liftoff that was due at the same instant). `stance` is therefore 
    always the EFFECTIVE contact state.

Usage (every control tick):
    sched.update(dt, landing_ok)                # landing_ok optional: None = trust the nominal timing
    sched.stance                                # (4,) bool, current contact
    sched.contact_horizon(N, mpc_dt)            # N x 4 bool list -> MPCProblem.contact
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

FL, FR, BR, BL = range(4)


@dataclass(frozen=True)
class GaitParams:
    name: str
    period_s: float
    duty: float                        # stance fraction of the cycle, per leg
    offsets: Tuple[float, float, float, float]   # phase offsets (FL, FR, BR, BL)
    event_driven_td: bool = False      # True: ground decides touchdown, schedule never freezes; False: park until contact
    trust_s: float = 0.05              # estimator: foot trust ramp after touchdown [s]
    min_swing_frac: float = 0.5        # event_driven_td: ignore contact before this fraction of the swing (liftoff scuffing)
    max_late_s: float = 0.08           # event_driven_td: a late foot is granted stance after this long even without contact


def sequential_offsets(duty: float) -> Tuple[float, float, float, float]:
    """Phase offsets (FL, FR, BR, BL) for a walk-order gait with the legs a quarter cycle apart, chosen so
    that FL lifts off exactly at phase 0. duty=0.75 gives (0.75, 0.25, 0.5, 0.0), the walk table below."""
    return (duty % 1.0, (duty - 0.50) % 1.0, (duty - 0.25) % 1.0, (duty - 0.75) % 1.0)


def min_feet_down(gait: GaitParams, n: int = 720) -> int:
    """Fewest feet on the ground at any phase of the gait (sampled mid-bin, so edges don't matter).
    With quarter-cycle spacing this is floor(4 * duty): 3 at 0.75, 2 for duty in [0.5, 0.75), 1 below 0.5."""
    off = np.asarray(gait.offsets)
    return int(min((((p + off) % 1.0) < gait.duty).sum() for p in (np.arange(n) + 0.5) / n))


GAITS: Dict[str, GaitParams] = {
    "stand": GaitParams("stand", 1.0, 1.0, (0.0, 0.0, 0.0, 0.0)),
    "walk": GaitParams("walk", 1.20, 0.75, (0.75, 0.25, 0.5, 0.0)),
    # Fast sequential gait with no flight phase. PLACEHOLDER period; take it from the Stage-0 math.
    # Keep duty >= 0.5: with quarter-cycle spacing that guarantees two feet down at all times
    # (0.45 would give single-support instants about 20% of the cycle, which no force can stabilise in roll AND pitch).
    "run": GaitParams("run", 0.50, 0.55, sequential_offsets(0.55), event_driven_td=True, trust_s=0.03,
                      min_swing_frac=0.7, max_late_s=0.05),
}


class ContactScheduler:
    def __init__(self, gait: str = "stand", gaits: Optional[Dict[str, GaitParams]] = None):
        self.gaits = dict(gaits or GAITS)             # copy the given gait table (or the defaults) so the caller's dict isn't modified
        self.gait = self.gaits[gait]                  # currently active gait
        self.phase = 0.0                              # global gait phase in [0, 1)
        self.stance = np.ones(4, dtype=bool)          # current contact state
        self.t_in_state = np.full(4, 1e9)             # time since the last transition [s]
        self.liftoff = np.zeros(4, dtype=bool)        # liftoff event flags, valid for the last update()
        self.touchdown = np.zeros(4, dtype=bool)      # touchdown event flags, valid for the last update()
        self.awaiting = np.zeros(4, dtype=bool)       # legs parked at the end of their swing, waiting for contact
        self._stopping = False                        # WALK -> STAND
        self._pending: Optional[str] = None           # gait to start once the stop completes (None = just stand)
        self._period = self.gait.period_s             # period in use [s]
        self._period_cmd: Optional[float] = None      # requested period, latched at phase wrap
        self._delay = 0.0                             # remaining start delay [s]; all legs stay in stance until it runs out
        self.late = np.zeros(4, dtype=bool)           # event_driven_td: legs past their scheduled touchdown, still in the air
        self._skip = np.zeros(4, dtype=bool)          # legs that sit out their first (partial) swing when a gait starts mid-cycle
        self._t_late = np.zeros(4)                    # how long each has been late [s]

    # ------------------------------------------------------------------ commands
    def set_gait(self, name: str, delay_s: float = 0.0) -> None:
        if name not in self.gaits:                    # reject unknown gait names
            raise KeyError(f"unknown gait '{name}', have {list(self.gaits)}")
        
        if name == self.gait.name:                    # re-request of the running gait cancels a stop
            self._stopping = False
            self._pending = None
        elif self.gait.name == "stand":               # standing -> anything: start right away
            self._start(name, delay_s)
        else:                                         # walking -> a different gait: must pass through stand
            self._stopping = True                     # begin the controlled stop
            self._pending = None if name == "stand" else name   # remember the follow-up gait unless the target is just stand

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
            dt -= used                                # whatever time is left over advances the gait normally
            if dt <= 1e-12:                           # still waiting: no events, all stance
                self.liftoff[:] = False
                self.touchdown[:] = False
                self.awaiting[:] = False
                return self.stance                    # all feet stay down
        
        prev = self.phase                             # phase before this tick
        phase = (prev + dt / self._period) % 1.0      # advance the phase by dt/period and wrap into [0, 1)
        period = self._period
        if phase < prev and self._period_cmd is not None and self.gait.name != "stand":   # phase wrapped and a new period was requested
            period = self._period_cmd                 # phase wrapped: no leg is mid-swing
        desired = self._desired(phase) | self._skip   # nominal stance mask for the new phase (+ legs sitting out their first swing)

        if self._stopping:                            # finish swings in progress, never start a new one
            still_swinging = (~self.stance) & (~desired)
            new = ~still_swinging                     # everyone else in stance
        else:
            new = desired                             # normal operation: follow the nominal schedule

        self.late = np.zeros(4, dtype=bool)
        if landing_ok is not None and self.gait.event_driven_td:
            new, phase = self._event_touchdown(new, phase, period, np.asarray(landing_ok, dtype=bool), dt)

        # touchdown gate: a leg that would land this tick but has no confirmed contact parks the whole schedule
        if landing_ok is not None and not self.gait.event_driven_td:   # None means "trust the nominal timing"
            blocked = (~self.stance) & new & ~np.asarray(landing_ok, dtype=bool)   # swinging legs about to land without confirmed contact
            if blocked.any():                         # at least one leg isn't ready to land
                self.liftoff = np.zeros(4, dtype=bool)     # no events while frozen
                self.touchdown = np.zeros(4, dtype=bool)
                self.t_in_state += dt                 # time still passes
                self.awaiting = blocked               # flag which legs we are waiting on
                return self.stance                    # return early WITHOUT committing phase/stance: the schedule is frozen
            
        self.awaiting = np.zeros(4, dtype=bool)       # nobody is parked this tick

        # commit
        self.phase, self._period = phase, period      # accept the new phase and (possibly new) period
        self._skip &= ~self._desired(phase)           # a skipping leg rejoins the schedule once its nominal stance begins

        self.liftoff = self.stance & ~new             # was in stance, now not: liftoff
        self.touchdown = ~self.stance & new           # was in swing, now stance: touchdown
        changed = self.liftoff | self.touchdown       # legs that switched state this tick
        self.t_in_state = np.where(changed, 0.0, self.t_in_state + dt)   # reset timer on a transition, otherwise keep counting
        self.stance = new                             # the new effective contact state

        if self._stopping and self.stance.all():      # stop finished: all four feet are down
            next = self._pending                      # gait queued behind the stop (note: shadows the builtin next())
            self._stopping, self._pending = False, None   # leave the stopping state
            self.gait, self.phase = self.gaits["stand"], 0.0   # switch to stand and reset the phase
            self._skip[:] = False
            self._period, self._period_cmd = self.gaits["stand"].period_s, None   # stand's period; drop any pending period request
            if next is not None:                      # a follow-up gait was queued (X -> Y)
                self._start(next)                     # start it from the fresh stand
        return self.stance                            # effective contact state after this tick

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
                nominal = ((self.phase + tau_eff / self._period + offset) % 1.0) < gait.duty
                stance = nominal | skip
                skip = skip & ~nominal
            if k == 0 and self.late.any():            # a late foot is still in the air right now
                stance = stance & ~self.late
            out.append([bool(s) for s in stance])     # convert numpy bools to plain Python bools
        return out                                    # N x 4 list of bools

    # ------------------------------------------------------------------ internals
    def _event_touchdown(self, new: np.ndarray, phase: float, period: float, ok: np.ndarray, dt: float):
        """Event-driven touchdown: the ground decides, the schedule adapts (nothing freezes).
        early: contact confirmed while the schedule still says swing -> land now and resync the global
               phase so that this leg's local phase is 0 (start of stance). Other legs follow the new phase.
        late:  schedule says stance but no confirmed contact -> the leg stays in swing (flagged in
               self.late), the phase keeps running, nothing freezes. Granted anyway after max_late_s."""
        g = self.gait
        off = np.asarray(g.offsets)
        swing_now = ~self.stance

        t_sw = max((1.0 - g.duty) * period, 1e-6)
        early = swing_now & ~new & ok & (self.t_in_state >= g.min_swing_frac * t_sw)
        if early.any():
            j = int(np.flatnonzero(early)[0])
            phase = float((-off[j]) % 1.0)
            new = (((phase + off) % 1.0) < g.duty) | self._skip

        pending = swing_now & new & ~ok
        self._t_late = np.where(pending, self._t_late + dt, 0.0)
        hold = pending & (self._t_late <= g.max_late_s)
        self.late = hold
        return new & ~hold, phase

    def _desired(self, phase: float) -> np.ndarray:
        return ((phase + np.asarray(self.gait.offsets)) % 1.0) < self.gait.duty   # nominal stance mask: local phase below duty = stance

    def _start(self, name: str, delay_s: float = 0.0) -> None:
        g = self.gaits[name]
        if min_feet_down(g) < 1:
            raise ValueError(f"gait '{name}' has instants with no foot down; flight phases are not supported")
        self.gait = g                                 # activate the new gait
        self.phase = 0.0                              # always start at phase 0
        # legs the schedule has mid-swing at phase 0 (duty < 0.75 puts some there) stay down until their first
        # nominal stance; the gait runs from 4 feet down without a transition gait
        self._skip = (np.asarray(g.offsets) % 1.0) > g.duty + 1e-9
        self._delay = max(float(delay_s), 0.0)        # optional start delay, never negative
        self._period = self._period_cmd if self._period_cmd is not None else self.gait.period_s
        self._stopping, self._pending = False, None   # clear any stop state