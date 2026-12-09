from typing import Callable, List, Optional, Tuple

import numpy as np

from .mpc import NUM_LEGS


class SwingCoordinator:
    """Owns everything about where the feet go: planning each swing (at liftoff and ahead of the
    MPC horizon), tracking the swing reference, the retry path while awaiting contact, and the
    per-foot bookkeeping (_planned, anchor_w, swing_err).

    Core still decides *when* (mode machine, gait command); this decides *where*.
    Core-owned things it needs are injected as callables so it never imports Core or Mode:
      com_pred_fn(tick, t_ahead)  -> (2,) predicted CoM xy at t_ahead
      heading_rot2_fn()           -> (2, 2) heading frame -> world
      gait_period_fn(latched)     -> walk-gait period [s]
    """

    def __init__(
        self,
        scheduler,
        swing,
        touchdown,
        lc,
        walk_gait: str,
        mpc_dt: float,
        com_pred_fn: Callable,
        heading_rot2_fn: Callable[[], np.ndarray],
        gait_period_fn: Callable[..., float],
    ):
        self.scheduler = scheduler
        self.swing = swing
        self.touchdown = touchdown
        self.lc = lc
        self._walk_gait = walk_gait
        self._mpc_dt = float(mpc_dt)
        self._com_pred = com_pred_fn
        self._heading_rot2 = heading_rot2_fn
        self._gait_period = gait_period_fn

        # legs whose landing target is already planned; cleared at touchdown
        self.planned = np.zeros(NUM_LEGS, dtype=bool)
        # world position each foot was planted at (touchdown, or the start of the walk)
        self.anchor_w = np.zeros((NUM_LEGS, 3))
        # per tick: |swing ref - foot| (world) [m], 0 if not swinging
        self.swing_err = np.zeros(NUM_LEGS)

    # ------------------------------------------------------------------ state Core pokes
    def clear_planned(self) -> None:
        self.planned[:] = False

    def set_anchor(self, foot_w: np.ndarray) -> None:
        self.anchor_w = foot_w.copy()

    # ------------------------------------------------------------------ planning
    def _plan_swing(self, tick, i: int, T_swing: float, T_stance: float, t_td: float) -> None:
        """Plan leg i's swing (start, Raibert target, ground z). t_td = time until touchdown."""
        Rz2 = self._heading_rot2()
        com_pred = self._com_pred(tick, t_td)
        others = [j for j in np.flatnonzero(self.scheduler.stance) if j != i]
        z_g = float(tick.foot_w[others, 2].mean()) if others else float(tick.foot_w[i, 2])
        hip_xy = com_pred + Rz2 @ self.lc.nominal_foot_body_m(i)[:2]

        # target slightly below the ground estimate: the foot arrives with a little force instead
        # of hovering at zero force where the contact detector flickers
        self.swing.begin(i, tick.foot_w[i], hip_xy, tick.s0.linear_vel[:2],
                         z_g - self.touchdown.cfg.overshoot_m, T_swing, T_stance)
        self.planned[i] = True

    def announce_targets(self, tick, landing: List[Optional[int]]) -> None:
        """For every leg that is down now but will swing and land inside the MPC horizon (this
        includes the push, when the foot is still down), store its landing target. Re-done every
        solve so it follows the current command."""
        gait = self.scheduler.gaits[self._walk_gait]
        period = self._gait_period(latched=True)
        T_swing, T_stance = (1.0 - gait.duty) * period, gait.duty * period
        for i in range(NUM_LEGS):
            if not self.scheduler.stance[i]:                 # already swinging: planned at liftoff
                continue
            if landing[i] is not None:
                self._plan_swing(tick, i, T_swing, T_stance, landing[i] * self._mpc_dt)
                self.swing.announce(i)

    # ------------------------------------------------------------------ per tick
    def update(self, tick) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (p_ref, v_ref) in world; only meaningful for legs that are in swing."""
        for i in np.flatnonzero(self.scheduler.touchdown):          # swing finished (contact confirmed)
            self.swing.end(i)
            self.planned[i] = False
            self.anchor_w[i] = tick.foot_w[i]
            self.touchdown.on_touchdown(i)

        if self.scheduler.liftoff.any():                            # (re)plan the swing once, at liftoff
            g = self.scheduler.gait
            T_swing, T_stance = self.scheduler.swing_time_s, g.duty * self.scheduler.period_s
            for i in np.flatnonzero(self.scheduler.liftoff):
                self._plan_swing(tick, int(i), T_swing, T_stance, t_td=T_swing)
                self.touchdown.on_liftoff(i)

        def plan_retry(i, T):
            self._plan_swing(tick, i, T, 0.0, t_td=T)

        p_ref, v_ref = tick.foot_w.copy(), np.zeros((NUM_LEGS, 3))
        prog = self.scheduler.swing_progress()
        self.swing_err[:] = 0.0
        for i in np.flatnonzero(~self.scheduler.stance):
            if not self.swing.active[i]:
                continue
            if self.scheduler.awaiting[i]:
                p_ref[i], v_ref[i] = self.touchdown.reference(int(i), tick.dt, self.swing, plan_retry)
            else:
                p_ref[i], v_ref[i] = self.swing.sample(i, prog[i])
            self.swing_err[i] = float(np.linalg.norm(p_ref[i] - tick.foot_w[i]))
        return p_ref, v_ref