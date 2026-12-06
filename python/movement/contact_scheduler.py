"""Contact scheduler: per-leg stance/swing state machine + contact mask for the MPC horizon.

Leg order is (FL, FR, BR, BL), same as gait.py.

Gait timing is phase based. A global phase in [0, 1) advances at dt / period. Leg i has
    lp_i = (phase + offset_i) mod 1
and is in stance while lp_i < duty, in swing while lp_i >= duty.

Convention: at phase 0 no leg may be *mid*-swing (a swing may start exactly at phase 0). Gaits
are only ever started from "stand" (all feet down), so the start is always supported.

Gait speed:  set_period(T)  changes the cycle period (faster / slower gait). The new period is
latched at the next phase wrap (phase 0), where no leg is mid-swing, so swing durations never
change under a swing in progress. Starting from stand applies it immediately.

Switching gaits:  set_gait(name)
    stand -> X : starts immediately at phase 0.
    X -> stand : "stopping": legs in swing finish their swing, legs in stance do not lift off
                 again. Once all four feet are down the gait becomes "stand".
    X -> Y     : goes through stand (stop X, then start Y).

Only "stand" and "walk" are defined: with a splayed stance, 2-foot gaits (trot/pace) leave a
line of support, so they are intentionally left out. Add entries to GAITS if that changes.

Touchdown gate:  update(dt, landing_ok)
    The schedule is nominal, the ground is not. A swing leg that is due to land this tick is only
    allowed to land if landing_ok[leg] is True (measured contact, confirmed by the caller). If not,
    the WHOLE scheduler freezes (phase / one-shot clock do not advance) with that leg parked at the
    very end of its swing: no touchdown event, stance[leg] stays False, and the next leg in the
    sequence does not lift off. `awaiting[leg]` is True while a leg is parked. When the caller
    confirms contact, the next update() runs normally and emits the touchdown (and any liftoff that
    was due at the same instant). `stance` is therefore always the EFFECTIVE contact state.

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


GAITS: Dict[str, GaitParams] = {
    "stand": GaitParams("stand", 1.0, 1.0, (0.0, 0.0, 0.0, 0.0)),
    # swing order BL -> FR -> BR -> FL, one foot up at a time (3-foot support, no 2-foot gaits).
    # duty > 0.75 would add short 4-foot overlaps between consecutive swings.
    "walk": GaitParams("walk", 1.20, 0.75, (0.75, 0.25, 0.5, 0.0)),
}


class ContactScheduler:
    def __init__(self, gait: str = "stand", gaits: Optional[Dict[str, GaitParams]] = None):
        self.gaits = dict(gaits or GAITS)
        self.gait = self.gaits[gait]
        self.phase = 0.0
        self.stance = np.ones(4, dtype=bool)          # current contact state
        self.t_in_state = np.full(4, 1e9)             # time since the last transition [s]
        self.liftoff = np.zeros(4, dtype=bool)        # event flags, valid for the last update()
        self.touchdown = np.zeros(4, dtype=bool)
        self.awaiting = np.zeros(4, dtype=bool)       # legs parked at the end of their swing, waiting for contact
        self._stopping = False
        self._pending: Optional[str] = None
        self._period = self.gait.period_s              # period in use [s]
        self._period_cmd: Optional[float] = None       # requested period, latched at phase wrap
        self._shot: Optional[list] = None      # one-shot step: [leg, swing_time, elapsed]
        self._shot_T: Optional[float] = None
        if gait != "stand":
            self._start(gait)

    # ------------------------------------------------------------------ commands
    def set_gait(self, name: str) -> None:
        if name not in self.gaits:
            raise KeyError(f"unknown gait '{name}', have {list(self.gaits)}")
        if name == self.gait.name:                    # re-request of the running gait cancels a stop
            self._stopping, self._pending = False, None
        elif self.gait.name == "stand":
            self._start(name)
        else:
            self._stopping = True
            self._pending = None if name == "stand" else name

    def set_period(self, period_s: float) -> None:
        """Request a new cycle period for the walking gait (applied at the next phase wrap)."""
        self._period_cmd = max(float(period_s), 1e-3)

    @property
    def period_s(self) -> float:
        return self._period

    @property
    def busy(self) -> bool:
        return self._shot is not None

    @property
    def swing_time_s(self) -> float:
        return self._shot_T if self._shot_T else (1.0 - self.gait.duty) * self._period

    @property
    def is_stopping(self) -> bool:
        return self._stopping

    # ------------------------------------------------------------------ tick
    def update(self, dt: float, landing_ok: Optional[np.ndarray] = None) -> np.ndarray:
        g = self.gait
        prev = self.phase
        phase = (prev + dt / self._period) % 1.0
        period = self._period
        if phase < prev and self._period_cmd is not None and g.name != "stand":
            period = self._period_cmd                  # phase wrapped: no leg is mid-swing
        desired = self._desired(phase)

        shot_el = None
        if self._shot is not None:
            leg, T, el = self._shot
            shot_el = el + dt
            new = np.ones(4, dtype=bool)
            new[leg] = not (0.0 <= shot_el < T)
        elif self._stopping:
            # finish swings in progress, never start a new one
            still_swinging = (~self.stance) & (~desired)
            new = ~still_swinging
        else:
            new = desired

        # touchdown gate: a leg that would land this tick but has no confirmed contact parks the
        # whole schedule (nothing is committed, so phase / shot clock stay where they were).
        if landing_ok is not None:
            blocked = (~self.stance) & new & ~np.asarray(landing_ok, dtype=bool)
            if blocked.any():
                self.liftoff = np.zeros(4, dtype=bool)
                self.touchdown = np.zeros(4, dtype=bool)
                self.t_in_state = self.t_in_state + dt
                self.awaiting = blocked
                return self.stance
        self.awaiting = np.zeros(4, dtype=bool)

        # commit
        self.phase, self._period = phase, period
        if self._shot is not None:
            self._shot[2] = shot_el
            if shot_el >= self._shot[1]:
                self._shot = None

        self.liftoff = self.stance & ~new
        self.touchdown = ~self.stance & new
        changed = self.liftoff | self.touchdown
        self.t_in_state = np.where(changed, 0.0, self.t_in_state + dt)
        self.stance = new

        if self._stopping and self.stance.all():
            nxt = self._pending
            self._stopping, self._pending = False, None
            self.gait, self.phase = self.gaits["stand"], 0.0
            self._period, self._period_cmd = self.gaits["stand"].period_s, None
            if nxt is not None:
                self._start(nxt)
        return self.stance

    # ------------------------------------------------------------------ queries
    def swing_progress(self) -> np.ndarray:
        """0 for stance legs, 0..1 through the swing for swing legs (for the swing trajectory)."""
        T_sw = max(self.swing_time_s, 1e-6)
        prog = np.clip(self.t_in_state / T_sw, 0.0, 1.0)
        return np.where(self.stance, 0.0, prog)

    def contact_horizon(self, n: int, dt: float) -> List[List[bool]]:
        """Contact mask for MPC steps 0..n-1; step k is sampled at the start of its interval, t + k dt.
        Step 0 therefore equals the current contact state."""
        g = self.gait
        off = np.asarray(g.offsets)
        lp_now = (self.phase + off) % 1.0
        out = []
        for k in range(n):
            tau = k * dt
            if self._shot is not None:
                leg, T, el = self._shot
                stance = np.ones(4, dtype=bool)
                swing = (-el <= tau < T - el)
                stance[leg] = not swing
            elif self._stopping:
                # a swing in progress ends at its window end; stance legs stay down
                remaining = np.where(lp_now >= g.duty, (1.0 - lp_now) * self._period, 0.0)
                swing = (~self.stance) & (tau < remaining)
                stance = ~swing
            else:
                stance = ((self.phase + tau / self._period + off) % 1.0) < g.duty
            out.append([bool(s) for s in stance])
        return out

    # ------------------------------------------------------------------ internals
    def _desired(self, phase: float) -> np.ndarray:
        g = self.gait
        return ((phase + np.asarray(g.offsets)) % 1.0) < g.duty

    def _start(self, name: str) -> None:
        self.gait = self.gaits[name]
        self.phase = 0.0
        self._period = self._period_cmd if self._period_cmd is not None else self.gait.period_s
        self._stopping, self._pending = False, None
        # state is all-stance here (we only start from stand); a swing starting exactly at
        # phase 0 shows up as a liftoff on the first update()


if __name__ == "__main__":
    s = ContactScheduler()
    dt = 0.001
    for name, t_run in (("walk", 1.7), ("stand", 1.5), ("walk", 0.9), ("stand", 1.5)):
        s.set_gait(name)
        n_swing_max, n_tick = 0, int(t_run / dt)
        for _ in range(n_tick):
            s.update(dt)
            n_swing_max = max(n_swing_max, int((~s.stance).sum()))
        print(f"{name:6s} -> gait={s.gait.name:5s} stopping={s.is_stopping} "
              f"max feet in swing={n_swing_max} stance={s.stance.astype(int)}")
    s.set_gait("walk")
    s.update(0.0501)
    print("horizon (walk):")
    for row in s.contact_horizon(10, 0.03):
        print("  ", np.array(row).astype(int))

    # touchdown gate: every landing is only confirmed 40 ms after the nominal landing time
    s = ContactScheduler()
    s.set_gait("walk")
    wait, max_swing, n_td = np.zeros(4), 0, 0
    for _ in range(int(4.0 / dt)):
        wait = np.where(s.awaiting, wait + dt, 0.0)
        s.update(dt, landing_ok=wait >= 0.04)
        max_swing = max(max_swing, int((~s.stance).sum()))
        n_td += int(s.touchdown.sum())
    print(f"gated walk: touchdowns={n_td}, max feet in swing={max_swing} (4.0 s)")