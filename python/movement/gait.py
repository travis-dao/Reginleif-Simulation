"""
GaitScheduler is event driven. One leg swings at a time (order FL, BR, FR, BL); a swing only ends
when the foot is MEASURED loaded again (touchdown), however long that takes. The next swing starts
right away, as soon as the three feet that stay down are loaded. With one leg swinging at a time
the duty is 0.75: each leg is down for 3 swing-times and up for 1.

Gait timing follows the target velocity with the step length held constant:
    body travel per stance = step length      ->  stance_s = L / v
    period T = stance_s / duty = L / (duty v),  swing = (1 - duty) T,  clamped to [T_min, T_max]
Below the speed that needs T_max the step shrinks (step = v * stance_s) instead of the gait slowing.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

FL, FR, BR, BL = range(4)

# [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
# controlled fall: no x/y position target, velocity and attitude carry the weight
Q_WALK = (5.0, 20.0, 10.0, 0.0, 0.0, 50.0, 1.0, 1.0, 0.5, 50.0, 30.0, 2.0, 0.0)


@dataclass(frozen=True)
class Gait:
    name: str
    period_s: float               # nominal full 4-leg cycle (baseline speed)
    duty: float                   # per-leg stance fraction -> 1.0 = stand
    step_height_mm: float = 50.0
    step_length_mm: float = 200.0   # stride per stance, held constant while speed allows
    max_reach_mm: float = 130.0     # foot excursion limit around neutral (clamps every landing target)
    period_min_s: float = 0.6       # fastest cycle (swing = 0.15 s)
    period_max_s: float = 0.8       # slowest cycle (swing = 0.4 s)
    mpc_Q: Optional[Tuple[float, ...]] = Q_WALK

    @property
    def is_stand(self) -> bool: return self.duty >= 1.0
    @property
    def stance_s(self) -> float: return self.duty * self.period_s
    @property
    def swing_s(self) -> float: return (1.0 - self.duty) * self.period_s

    # ---- velocity -> gait timing (mm/s in, seconds / mm out) ----
    @property
    def v_nom_mm_s(self) -> float:
        """Speed at which the nominal period gives exactly the full step length."""
        return self.step_length_mm / max(self.stance_s, 1e-6)

    @property
    def v_max_mm_s(self) -> float:
        """Fastest speed the step length supports at the shortest period."""
        return self.step_length_mm / max(self.duty * self.period_min_s, 1e-6)

    def period_for(self, v_mm_s: float) -> float:
        if v_mm_s <= 1e-3:
            return self.period_max_s
        t = self.step_length_mm / (self.duty * v_mm_s)
        return min(max(t, self.period_min_s), self.period_max_s)

    def step_for(self, v_mm_s: float) -> float:
        """Stride per stance: the full step length unless the period is clamped slow."""
        v = min(max(v_mm_s, 0.0), self.v_max_mm_s)
        return min(self.step_length_mm, v * self.duty * self.period_for(v))


STAND = Gait("stand", 0.30, 1.00)
WALK = Gait("walk", 1.2, 0.75)      # 1.2 s cycle, 0.3 s swing, 0.9 s stance -> 222 mm/s for a 200 mm step

GAITS = {g.name: g for g in (STAND, WALK)}


class GaitScheduler:
    """Single source of truth for contact: the legs AND the MPC contact table both read it."""

    def __init__(self, gait: Gait = STAND, order=(FL, BR, FR, BL), min_swing_frac: float = 0.5):
        self.gait, self.pending = gait, None
        self.order = tuple(order)
        self.min_swing_frac = min_swing_frac
        self.period = WALK.period_s                 # requested cycle time (set_period), applied at swing start
        self.t_swing = (1.0 - WALK.duty) * self.period   # latched for the swing in progress
        self.min_swing = self.min_swing_frac * self.t_swing
        self.swinging, self.k, self.t, self._lifted = False, 0, 0.0, False

    # -------------------------- control --------------------------
    def set_period(self, period_s: float) -> None:
        """Cycle time for the NEXT swing. The swing in progress keeps its latched duration."""
        self.period = period_s

    def _next_swing_s(self) -> float:
        return (1.0 - self.gait.duty) * self.period

    def request(self, g: Gait) -> None:
        if g.is_stand:
            if not self.gait.is_stand:
                self.pending = g
                if not self.swinging:                       # between swings: stop right away
                    self.gait, self.pending = g, None
        else:
            self.pending = None
            if self.gait.is_stand:
                self.swinging, self.t = False, 0.0          # first swing as soon as the other feet are loaded
            self.gait = g

    def advance(self, dt_s: float, loaded=None) -> None:
        """loaded: (4,) bools of MEASURED foot contact (None = assume all loaded)."""
        if self.gait.is_stand:
            return
        loaded = [True] * 4 if loaded is None else loaded
        self.t += dt_s
        if self.swinging:
            j = self.order[self.k]
            self._lifted |= not loaded[j]
            if self._lifted and self.t >= self.min_swing and loaded[j]:     # measured touchdown
                self.swinging, self.k, self.t = False, (self.k + 1) % 4, 0.0
                if self.pending is not None:
                    self.gait, self.pending = self.pending, None
        else:
            # start the next swing as soon as the three feet that STAY down are loaded. The foot
            # about to lift is not required to be loaded: a far-behind foot carries little force
            # and would otherwise block the whole sequence.
            nxt = self.order[self.k]
            if all(l for i, l in enumerate(loaded) if i != nxt):
                self.t_swing = self._next_swing_s()          # latch the timing for this swing
                self.min_swing = self.min_swing_frac * self.t_swing
                self.swinging, self.t, self._lifted = True, 0.0, False

    # -------------------------- queries (now) --------------------------
    def leg_phase(self, i: int) -> Tuple[bool, float]:
        """(in_stance, swing progress 0..1; saturates at 1 while the foot is late)."""
        if self.swinging and i == self.order[self.k]:
            return False, min(self.t / self.t_swing, 1.0)
        return True, 0.0

    def overdue_s(self, i: int) -> float:
        return max(self.t - self.t_swing, 0.0) if (self.swinging and i == self.order[self.k]) else 0.0

    def swing_s_for(self, i: int) -> float:
        return self.t_swing

    def settled(self) -> bool:
        return self.gait.is_stand and self.pending is None

    # -------------------------- queries (future, for MPC) --------------------------
    def contact_at(self, tau: float) -> List[bool]:
        """Nominal future timeline (clock based; the MPC only needs the expected touchdown)."""
        if self.gait.is_stand:
            return [True] * 4
        sw, k, t = self.swinging, self.k, self.t
        t_next = self._next_swing_s()
        rem = max(self.t_swing - t, 0.03) if sw else 0.0
        while tau > rem:
            tau -= rem
            if sw:
                k = (k + 1) % 4
            sw = not sw
            rem = t_next if sw else 0.0
        c = [True] * 4
        if sw:
            c[self.order[k]] = False
        return c