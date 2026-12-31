from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..mpc.mpc import NUM_LEGS


@dataclass(frozen=True)
class FootContext:
    """Core-side facts the coordinator needs, snapshotted by Core right before each call.
    Replaces the old injected callables, so the coordinator never calls back into Core."""
    heading_rot2: np.ndarray                    # (2, 2) heading frame -> world
    period_latched: float                       # walk-gait period actually in effect [s]
    com_pred: Callable[[float], np.ndarray]     # t_ahead -> (2,) predicted CoM xy; only valid during the call
    yaw_rate: float = 0.0
    raibert: bool = True                        # False: no velocity correction on the landing spot


@dataclass(frozen=True)
class FootPlan:
    """Result of announce_targets: what build_problem needs, passed explicitly."""
    planned: np.ndarray     # (4,) bool: landing target already planned
    target: np.ndarray      # (4, ...) swing landing targets (copy of swing.target)


class SwingCoordinator:
    """Owns everything about where the feet go: planning each swing (at liftoff and ahead of the
    MPC horizon), tracking the swing reference, the retry path while awaiting contact, and the
    per-foot bookkeeping (_planned, anchor_w, swing_err).

    Core decides *when* (mode machine, gait command) and passes what it knows per call in a
    FootContext; this decides *where*. It never imports or calls back into Core.
    """

    def __init__(self, scheduler, swing, touchdown, lc, walk_gait: str, mpc_dt: float, vel_filter_tau_s: float = 0.05,
                 retarget_until: float = 0.7):
        self.scheduler = scheduler
        self.swing = swing
        self.touchdown = touchdown
        self.lc = lc
        self._walk_gait = walk_gait
        self._mpc_dt = mpc_dt
        self._retarget_until = retarget_until    # swing progress after which the target freezes; 0 = off

        # legs whose landing target is already planned; cleared at touchdown
        self.planned = np.zeros(NUM_LEGS, dtype=bool)
        # world position each foot was planted at (touchdown, or the start of the walk)
        self.anchor_w = np.zeros((NUM_LEGS, 3))
        # per tick: |swing ref - foot| (world) [m], 0 if not swinging
        self.swing_err = np.zeros(NUM_LEGS)

        # vel filter
        self._vel_tau = vel_filter_tau_s
        self._v_filt = np.zeros(2)       # low-passed CoM velocity (world xy) used for the Raibert term
        self._v_filt_init = False

    # ---------------------------------- state Core pokes ----------------------------------
    def clear_planned(self) -> None:
        self.planned[:] = False

    def set_anchor(self, foot_w: np.ndarray) -> None:
        self.anchor_w = foot_w.copy()

    # ---------------------------------- planning ----------------------------------
    def _plan_swing(self, tick, ctx: FootContext, i: int, T_swing: float, T_stance: float, t_td: float) -> None:
        """Plan leg i's swing (start, Raibert target, ground z). t_td = time until touchdown."""
        others = [j for j in np.flatnonzero(self.scheduler.stance) if j != i]
        z_g = float(tick.foot_w[others, 2].mean()) if others else float(tick.foot_w[i, 2])
        t_mid = t_td + 0.5 * T_stance
        yaw_mid = tick.motion.yaw + ctx.yaw_rate * t_mid
        c, s = np.cos(yaw_mid), np.sin(yaw_mid)
        R_mid = np.array([[c, -s], [s, c]])
        hip_xy = ctx.com_pred(t_mid) + R_mid @ self.lc.nominal_foot_body_m(i)[:2]

        # positive if actual vel > command vel
        # print(f"{self.swing.target[i, :2] - hip_xy} | vel err = {self._v_filt - tick.motion.vel_heading}")

        # with filtered vel (passing vel_cmd as the velocity zeroes the Raibert error)
        v_xy = self._v_filt if ctx.raibert else self.swing.vel_cmd
        self.swing.begin(i, tick.foot_w[i], hip_xy, v_xy, z_g - self.touchdown.cfg.overshoot_m, T_swing, T_stance=0.0)
        self.planned[i] = True

    def announce_targets(self, tick, ctx: FootContext, landing: List[Optional[int]]) -> FootPlan:
        """For every leg that is down now but will swing and land inside the MPC horizon, store 
        its landing target. Re-done every solve so it follows the current command. Returns the 
        plan the MPC problem is built from."""
        gait = self.scheduler.gait
        if gait.name == "stand":
            gait = self.scheduler.gaits[self._walk_gait]
        T_swing = (1.0 - gait.duty) * ctx.period_latched
        T_stance = gait.duty * ctx.period_latched
        for i in range(NUM_LEGS):
            if not self.scheduler.stance[i]:                 # already swinging: planned at liftoff
                continue
            if landing[i] is not None:
                self._plan_swing(tick, ctx, i, T_swing, T_stance, landing[i] * self._mpc_dt)
                self.swing.announce(i)
        return FootPlan(planned=self.planned.copy(), target=np.array(self.swing.target, copy=True))

    # ---------------------------------- per tick ----------------------------------
    def update(self, tick, ctx: FootContext) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (p_ref, v_ref) in world; only meaningful for legs that are in swing."""
        self._track_velocity(tick.s0.linear_vel[:2], tick.dt)
        for i in np.flatnonzero(self.scheduler.touchdown):          # swing finished (contact confirmed)
            self.swing.end(i)
            self.planned[i] = False
            self.anchor_w[i] = tick.foot_w[i]
            self.touchdown.on_touchdown(i)

        if self.scheduler.liftoff.any():                            # (re)plan the swing once, at liftoff
            g = self.scheduler.gait
            T_swing, T_stance = self.scheduler.swing_time_s, g.duty * self.scheduler.period_s
            for i in np.flatnonzero(self.scheduler.liftoff):
                self._plan_swing(tick, ctx, int(i), T_swing, T_stance, t_td=T_swing)
                self.touchdown.on_liftoff(i)

        self._retarget(tick, ctx)

        def plan_retry(i, T):
            self._plan_swing(tick, ctx, i, T, 0.0, t_td=T)

        p_ref, v_ref = tick.foot_w.copy(), np.zeros((NUM_LEGS, 3))
        prog = self.scheduler.swing_progress()
        self.swing_err[:] = 0.0
        for i in np.flatnonzero(~self.scheduler.stance):
            if not self.swing.active[i]:
                continue
            if self.scheduler.late[i]:      # past its scheduled touchdown, no contact yet (grace or parked): reach down / retry
                p_ref[i], v_ref[i] = self.touchdown.reference(int(i), tick.dt, self.swing, plan_retry)
            else:
                p_ref[i], v_ref[i] = self.swing.sample(i, prog[i])
            self.swing_err[i] = float(np.linalg.norm(p_ref[i] - tick.foot_w[i]))
        return p_ref, v_ref

    def _retarget(self, tick, ctx: FootContext) -> None:
        """Move the landing xy of swinging feet using the latest state. Start point, ground z
        and swing duration stay as set at liftoff."""
        T_stance = self.scheduler.gait.duty * self.scheduler.period_s
        prog = self.scheduler.swing_progress()
        for i in np.flatnonzero(~self.scheduler.stance):
            if not self.swing.active[i] or self.scheduler.late[i] or prog[i] >= self._retarget_until:
                continue
            start, z_g = self.swing.start[i].copy(), self.swing.target[i, 2]
            T_swing = self.swing.T_sw[i]
            self._plan_swing(tick, ctx, int(i), T_swing, T_stance, t_td=(1.0 - prog[i]) * T_swing)
            self.swing.start[i], self.swing.target[i, 2] = start, z_g

    # ---------------------------------- tracking ----------------------------------
    def _track_velocity(self, v_xy: np.ndarray, dt: float) -> None:
        v = np.asarray(v_xy, dtype=float)
        if not self._v_filt_init:
            self._v_filt, self._v_filt_init = v.copy(), True
            return
        self._v_filt += (dt / (self._vel_tau + dt)) * (v - self._v_filt)