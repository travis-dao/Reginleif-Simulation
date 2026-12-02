"""Phase-based gait definition + scheduler (replaces the sequential swing clock).

Leg order everywhere: FL, FR, BR, BL  (matches your estimator / right legs = 1, 2).
One phase variable `phi` in [0,1) advances at 1/period. Leg i is at phase (phi + offset_i) % 1:
    phase <  duty  -> stance   (progress = phase / duty)
    phase >= duty  -> swing    (progress = (phase - duty) / (1.0 - duty))
duty < 0.5 on a bound/pronk gives a real flight phase.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

FL, FR, BR, BL = range(4)

# [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
Q_WALK  = (0.25, 0.25, 10.0, 2.0, 2.0, 50.0, 0.0, 0.0, 0.3, 0.2, 0.2, 0.1, 0.0)
Q_BOUND = (0.25, 2.00, 10.0, 2.0, 2.0, 50.0, 0.1, 1.0, 0.3, 0.2, 0.2, 0.1, 0.0)

@dataclass(frozen=True)
class Gait:
    name: str
    period_s: float
    duty: float # stance fraction -> 1.0 = stand (clock frozen)
    offsets: Tuple[float, float, float, float]
    step_height_mm: float = 25.0
    max_reach_mm: float = 60 # foot excursion limit around neutral
    mpc_Q: Optional[Tuple[float, ...]] = Q_WALK

    @property
    def is_stand(self) -> bool: return self.duty >= 1.0
    @property
    def stance_s(self) -> float: return self.duty * self.period_s
    @property
    def swing_s(self) -> float: return (1.0 - self.duty) * self.period_s

    def phase(self, i: int, phi: float) -> float: return (phi + self.offsets[i]) % 1.0
    def in_stance(self, i: int, phi: float) -> bool: return self.phase(i, phi) < self.duty

STAND = Gait("stand", 0.30, 1.00, (0.0, 0.0, 0.0, 0.0))
WALK  = Gait("walk",  1.6,  0.75, (0.75, 0.25, 0.5, 0.0), step_height_mm=40.0)   # swing 0.4 s
WALK_B  = Gait("walk_b",  2.0,  0.8, (0.5, 0.0, 0.75, 0.25), step_height_mm=40.0, max_reach_mm=40.0)   # swing 0.4 s
TURN_R  = Gait("turn_r",  2.0,  0.8, (0.0, 0.75, 0.5, 0.25), step_height_mm=40.0, max_reach_mm=40.0)   # swing 0.4 s
TURN_L  = Gait("turn_l",  2.0,  0.8, (0.75, 0.0, 0.25, 0.5), step_height_mm=40.0, max_reach_mm=40.0)   # swing 0.4 s
TROT  = Gait("trot",  0.35, 0.55, (0.0, 0.5, 0.0, 0.5),   step_height_mm=30.0)   # duty .55: small overlap, safer on servos
PACE  = Gait("pace",  0.35, 0.55, (0.0, 0.5, 0.5, 0.0),   step_height_mm=30.0)
BOUND = Gait("bound", 0.30, 0.40, (0.0, 0.0, 0.5, 0.5),   step_height_mm=35.0, mpc_Q=Q_BOUND)
PRONK = Gait("pronk", 0.30, 0.35, (0.0, 0.0, 0.0, 0.0),   step_height_mm=35.0, mpc_Q=Q_BOUND)

GAITS = {g.name: g for g in (STAND, WALK, WALK_B, TURN_R, TURN_L, TROT, PACE, BOUND, PRONK)}

class GaitScheduler:
    """Single source of truth for contact: the legs AND the MPC contact table both read it.

    Gait changes are queued and applied at the next cycle boundary (immediately from stand).
    Any swing in flight at the switch is finished with its old timing (`_fin`), so a leg is never
    yanked to the ground mid-swing.
    """

    def __init__(self, gait: Gait = STAND):
        self.gait = gait
        self.pending: Optional[Gait] = None
        self.phi = 0.0
        self._fin = [0.0] * 4 # remaining seconds of a swing that outlives a gait switch
        self._fin_total = [1.0] * 4
        self.last_swing = -1

    # -------------------------- control --------------------------
    def request(self, gait: Gait) -> None:
        if gait is self.gait:
            self.pending = None
            return
        self.pending = gait
        if self.gait.is_stand or gait.is_stand:
            self._apply_pending()

    def advance(self, dt_s: float) -> None:
        for i in range(4):
            self._fin[i] = max(0.0, self._fin[i] - dt_s)
        if self.gait.is_stand:
            return # clock frozen while standing
        phi_prev = self.phi
        self.phi += dt_s / self.gait.period_s
        if self.phi >= 1.0:
            self.phi -= 1.0
            if self.pending is not None:
                self._apply_pending(phi_prev, dt_s)

    def _apply_pending(self, phi_prev: Optional[float] = None, elapsed_s: float = 0.0) -> None:
        """phi_prev = phase just BEFORE the cycle boundary. Only legs that were already airborne
        then are finished with the old timing; a swing that would only have started at the
        boundary is dropped (the new gait / STAND owns it)."""
        old, new = self.gait, self.pending
        if not old.is_stand:
            phi_eval = self.phi if phi_prev is None else phi_prev
            for i in range(4):
                ph = old.phase(i, phi_eval)
                if ph >= old.duty: # airborne under the old gait -> let it land before switching
                    rem = (1.0 - (ph - old.duty) / (1.0 - old.duty)) * old.swing_s - elapsed_s
                    if rem > self._fin[i]:
                        self._fin[i], self._fin_total[i] = rem, old.swing_s
        carry = 0.0 if (old.is_stand or new.is_stand) else self.phi * old.period_s / new.period_s
        self.gait, self.pending, self.phi = new, None, carry

    # -------------------------- queries (now) --------------------------
    def leg_phase(self, i: int) -> Tuple[bool, float]:
        """(in_stance, progress 0..1 within the current stance/swing)."""
        if self._fin[i] > 0.0:
            return False, 1.0 - self._fin[i] / self._fin_total[i]
        g = self.gait
        ph = g.phase(i, self.phi)
        if ph < g.duty:
            return True, ph / g.duty
        else:
            return False, (ph - g.duty) / max(1.0 - g.duty, 1e-9)

    def swing_s_for(self, i: int) -> float:
        return self._fin_total[i] if self._fin[i] > 0.0 else self.gait.swing_s

    # -------------------------- queries (future, for MPC) --------------------------
    def in_stance(self, i: int, t: float = 0.0) -> bool:
        g, fin = self.gait, self._fin[i]
        if self.pending is not None and not g.is_stand:
            tw = (1.0 - self.phi) * g.period_s                  # time to the cycle boundary
            if t >= tw:
                rem = max(fin - tw, self._swing_left(i, tw))
                if t - tw < rem:
                    return False
                return self.pending.in_stance(i, (t - tw) / self.pending.period_s)
        if t < fin:
            return False
        return g.in_stance(i, self.phi + t / g.period_s)

    def contact_at(self, t: float) -> List[bool]:
        return [self.in_stance(i, t) for i in range(4)]

    def _swing_left(self, i: int, tw: float) -> float:
        g = self.gait
        ph = g.phase(i, self.phi + tw / g.period_s)
        if ph < g.duty:
            return 0.0
        else:
            return (1.0 - (ph - g.duty) / max(1.0 - g.duty, 1e-9)) * g.swing_s

    def settled(self) -> bool:
        return self.gait.is_stand and self.pending is None and max(self._fin) <= 0.0