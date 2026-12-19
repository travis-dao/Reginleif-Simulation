"""When to solve the MPC, and what to do with the answer.

Owns the solve cadence and the last-good-force fallback. It does not build problems (see
mpc_problem.build_problem) and knows nothing about modes, gaits or swings.
"""
from typing import Optional

import numpy as np

from .mpc import MPC, MPCProblem, MPCResult, NUM_LEGS


class MPCRunner:
    def __init__(self, mpc: MPC, solve_period_s: float = 0.03):
        self.mpc = mpc
        self.solve_period_s = solve_period_s
        self.last_result: Optional[MPCResult] = None
        self._f_world = np.zeros((NUM_LEGS, 3))
        self._t_since = 0.0                    # time since the last solve
        self._force_next = True                # solve on the very first tick

    @property
    def f_world(self) -> np.ndarray:
        """Foot ground forces (4, 3) from the last successful solve; zeros until there is one."""
        return self._f_world

    def reset(self) -> None:
        """Restart the cadence (on engage): solve on the next tick."""
        self._t_since = 0.0
        self._force_next = True

    def advance(self, dt_s: float) -> None:
        """Call once per control tick, before due()."""
        self._t_since += dt_s

    def due(self, contact_changed: bool) -> bool:
        """True if this tick should solve: first tick, a contact event, or the period elapsed."""
        return self._force_next or contact_changed or self._t_since >= self.solve_period_s

    def solve(self, problem: MPCProblem) -> MPCResult:
        self._t_since, self._force_next = 0.0, False
        res = self.mpc.solve(problem)
        self.last_result = res
        if res.success:                        # on failure keep the last good forces
            self._f_world = res.u0.foot_ground_force.copy()
        return res