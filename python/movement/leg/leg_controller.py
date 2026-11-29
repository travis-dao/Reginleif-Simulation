from typing import List, Optional
import math

from movement.motion.gait import Gait, GaitScheduler, STAND, WALK
from movement.motion.mpc import State

from .leg import Leg
from .leg_config import Offset, Theta3, Vec3
from .movement import LegDriver

NUM_SERVOS = 12


def leg_to_body_frame(leg: int, foot_pos_lf: Vec3) -> Vec3:
    """Leg-frame foot position -> body-frame position."""
    return Offset.leg_base_pos_bf[leg] + foot_pos_lf


def body_to_leg_frame(leg: int, foot_pos_bf: Vec3) -> Vec3:
    return foot_pos_bf - Offset.leg_base_pos_bf[leg]


class LegController:
    """Drives the four legs from a GaitScheduler (single source of truth for contact).
    The MPC reads the same scheduler through contact_table(), so legs and MPC never disagree.
    """

    def __init__(self, model, data, gait: Gait = STAND, moving_gait: Gait = WALK):
        self.legs: List[Optional[Leg]] = [None] * 4
        self.driver: LegDriver = LegDriver(model, data, debug=False)

        self.target_angles: List[Theta3] = [Theta3() for _ in range(4)]
        self.target_angles_buffer: List[float] = [0.0] * NUM_SERVOS

        self.scheduler = GaitScheduler(gait)
        # gait used whenever the body is commanded to move (STAND is never a moving gait)
        self.moving_gait: Gait = gait if not gait.is_stand else (moving_gait if not moving_gait.is_stand else WALK)

        self._nom_bf = [leg_to_body_frame(i, Offset.neutral_foot_pos_lf[i]) for i in range(4)]
        self.max_step_y_mm = 100.0           # tune: sideways reach of the coxa
        self.a_v_mm_s2 = 300.0               # twist slew limits, tune
        self.a_w_rad_s2 = 0.5
        self._cmd = (0.0, 0.0)               # requested (v mm/s, w rad/s)
        self._v = 0.0                        # achieved sweep twist
        self._w = 0.0
        self._geom = (0.0, 0.0)              # twist that defines step geometry

        self._state = State()
        self.body_roll = 0.0
        self.body_pitch = 0.0

        # --- recenter-on-stop ---
        self.recenter_enabled = True
        self.recenter_swing_s = 0.35
        self.recenter_step_mm = 20.0     # lift height for recentering swings
        self.recenter_tol_mm = 3.0
        self._rc_leg = -1
        self._rc_t = 0.0
        self.recenter_min_margin_mm = 15.0    # CoM must stay this far inside the 3-foot triangle
        self.recenter_margin_gain = 0.5       # score weight on margin
        self.recenter_margin_cap_mm = 40.0    # margin credit saturates here
        self.recenter_diag_bonus_mm = 5.0     # prefer diagonal partner of the last-moved leg
        self.recenter_com_bf = (0.0, 0.0)     # CoM (x, y) in body frame, mm; tune to your robot
        self._rc_last = -1

        for i in range(4):
            self.legs[i] = Leg(i)

    # --------------------------- commands ---------------------------
    def set_body_command(self, v_mm_s: float, w_rad_s: float) -> None:
        self._cmd = (v_mm_s, w_rad_s)

    def body_twist(self):
        """Achieved (v mm/s, w rad/s) the stance feet are producing now."""
        return self._v, self._w

    def request_gait(self, gait: Gait) -> None:
        """Queue a gait. Applied at the next cycle boundary (immediately from STAND).
        A moving gait is held off while a recentering swing is airborne; Core re-requests
        every solve, so it starts as soon as that foot has landed."""
        if not gait.is_stand:
            self.moving_gait = gait
            if self._rc_leg >= 0:
                return
        self.scheduler.request(gait)

    def request_start(self) -> None:
        self.request_gait(self.moving_gait)

    def request_stop(self) -> None:
        self.request_gait(STAND)

    def is_idle(self) -> bool:
        """STAND, nothing pending, and every swing has landed."""
        return self.scheduler.settled()

    @property
    def current_gait(self) -> Gait:
        return self.scheduler.gait

    # --------------------------- queries ---------------------------
    def stance_flags(self) -> List[bool]:
        """Actual per-leg stance state (True = foot on the ground) -- estimator input."""
        return [leg.is_grounded() for leg in self.legs]

    def get_swing_leg(self) -> int:
        """First leg currently in swing, -1 if all planted (kept for debugging / compat)."""
        for i, leg in enumerate(self.legs):
            if not leg.is_grounded():
                return i
        return -1

    def contact_table(self, n: int, dt: float) -> List[List[bool]]:
        table = [self.scheduler.contact_at((k + 0.5) * dt) for k in range(n)]
        if self._rc_leg >= 0:
            rem = self.recenter_swing_s - self._rc_t
            for k in range(n):
                if (k + 0.5) * dt < rem:
                    table[k][self._rc_leg] = False
        return table

    def swing_time_remaining_s(self, i: int) -> float:
        return self.legs[i].swing_time_remaining_s()

    # --------------------------- update ---------------------------
    def update(self, dt_s: float, state: State | None = None):
        if state is not None:
            self._state = state

        self.scheduler.advance(dt_s)
        self._update_twist(dt_s)
        self._update_recenter(dt_s)

        step_h = self.scheduler.gait.step_height_mm
        rc_landed = False
        for i in range(4):
            landing = None
            h = step_h
            if i == self._rc_leg:
                rc_landed = self._rc_t >= self.recenter_swing_s
                in_stance = rc_landed                    # True -> touchdown on swing_target
                progress = min(self._rc_t / self.recenter_swing_s, 1.0)
                swing_s = self.recenter_swing_s
                landing = Offset.neutral_foot_pos_lf[i]  # explicit: exactly neutral
                h = self.recenter_step_mm
            else:
                in_stance, progress = self.scheduler.leg_phase(i)
                swing_s = self.scheduler.swing_s_for(i)
            self.target_angles[i] = self.legs[i].update(dt_s, in_stance, progress, swing_s, h, landing)
            self.driver.set_angles(i, self.target_angles[i])

        if rc_landed:
            self._rc_leg = -1

    # --------------------------- recenter ---------------------------
    def _foot_err_mm(self, i: int) -> float:
        n, t = Offset.neutral_foot_pos_lf[i], self.legs[i].foot_state.target
        return math.hypot(t.x - n.x, t.y - n.y)

    def _support_margin_mm(self, lift: int) -> float:
        """Signed distance (mm) from the CoM to the nearest edge of the triangle formed by the
        three feet that stay down if `lift` leaves the ground. Negative = CoM outside."""
        pts = []
        for j in range(4):
            if j == lift:
                continue
            p = leg_to_body_frame(j, self.legs[j].foot_state.target)
            pts.append((p.x, p.y))
        cx, cy = self.recenter_com_bf
        area = ((pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1]) - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0]))
        if abs(area) < 1e-6:
            return -1e9                                  # degenerate triangle
        sgn = 1.0 if area > 0.0 else -1.0                # make "inside" positive for either winding
        margin = float("inf")
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ex, ey = pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]
            length = math.hypot(ex, ey)
            if length < 1e-9:
                return -1e9
            d = sgn * (ex * (cy - pts[a][1]) - ey * (cx - pts[a][0])) / length
            margin = min(margin, d)
        return margin

    def _pick_recenter_leg(self) -> int:
        """Choose the next leg to recenter, or -1 if all feet are within tolerance."""
        cands = []
        for i in range(4):
            err = self._foot_err_mm(i)
            if err > self.recenter_tol_mm:
                cands.append((i, err, self._support_margin_mm(i)))
        if not cands:
            self._rc_last = -1
            return -1

        safe = [c for c in cands if c[2] >= self.recenter_min_margin_mm]
        if not safe:
            return max(cands, key=lambda c: c[2])[0]     # least-bad: most stable lift

        diag = (self._rc_last + 2) % 4 if self._rc_last >= 0 else -1

        def score(c):
            i, err, m = c
            s = err + self.recenter_margin_gain * min(m, self.recenter_margin_cap_mm)
            return s + (self.recenter_diag_bonus_mm if i == diag else 0.0)

        return max(safe, key=score)[0]                   # ties -> lowest index

    def _update_recenter(self, dt_s: float) -> None:
        """Standing still: lift the most off-centre foot, put it on neutral, repeat.
        One leg at a time. A swing already in the air always runs to completion, even if a
        gait was requested meanwhile; new swings only start when fully settled."""
        if self._rc_leg >= 0:
            self._rc_t += dt_s
            return
        if not (self.recenter_enabled and self.scheduler.settled()):
            return
        if not all(leg.is_grounded() for leg in self.legs):   # last gait swing still landing
            return
        worst = self._pick_recenter_leg()
        if worst >= 0:
            self._rc_leg, self._rc_t = worst, 0.0
            self._rc_last = worst

    def is_recentered(self) -> bool:
        return (self.scheduler.settled() and self._rc_leg < 0 and
                all(self._foot_err_mm(i) <= self.recenter_tol_mm for i in range(4)))

    # --------------------------- mpc / kinematic helpers ---------------------------
    def apply_mpc_corrections(self, offsets_lf: List[Vec3]) -> None:
        for leg, off in zip(self.legs, offsets_lf):
            leg.set_mpc_offset(off)

    def foot_positions_body(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].get_current_leg_pos()) for i in range(4)]

    def landing_targets_body(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].get_nominal_landing_pos()) for i in range(4)]

    # --------------------------- twist / step geometry ---------------------------
    def _active_gait(self) -> Gait:
        """Gait whose stance time / reach define the step geometry (STAND -> the one we'd start)."""
        g = self.scheduler.gait
        return self.moving_gait if g.is_stand else g

    def _stopping(self) -> bool:
        p = self.scheduler.pending
        return (not self.scheduler.gait.is_stand) and p is not None and p.is_stand

    def _limit(self, v: float, w: float, gait: Gait):
        """Scale (v, w) together (keeps R = v/w) so no foot exceeds the gait's reach / coxa reach."""
        T = gait.stance_s
        span = 2.0 * gait.max_reach_mm          # full foot excursion over one stance
        k = 1.0
        for p in self._nom_bf:
            sx = abs(v - w * p.y) * T
            sy = abs(w * p.x) * T
            k = min(k, span / sx if sx > 1e-9 else 1.0,
                    self.max_step_y_mm / sy if sy > 1e-9 else 1.0)
        return v * k, w * k

    def _update_twist(self, dt_s: float) -> None:
        g = self._active_gait()

        if self.scheduler.gait.is_stand:
            self._v = self._w = 0.0                            # nothing sweeps
            self._geom = self._limit(*self._cmd, g)            # so the first swing lands correctly
        elif self._stopping():
            pass                                               # hold last twist until the cycle ends
        else:
            vc, wc = self._limit(*self._cmd, g)
            self._geom = (vc, wc)
            self._v += max(-self.a_v_mm_s2 * dt_s, min(self.a_v_mm_s2 * dt_s, vc - self._v))
            self._w += max(-self.a_w_rad_s2 * dt_s, min(self.a_w_rad_s2 * dt_s, wc - self._w))

        vg, wg = self._geom
        T = g.stance_s
        for leg, p in zip(self.legs, self._nom_bf):
            vel = Vec3(-(self._v - self._w * p.y), -(self._w * p.x), 0.0)
            step = Vec3((vg - wg * p.y) * T, (wg * p.x) * T, 0.0)
            leg.set_stance(vel, step)

    # ------------------------------------------------------------------
    @property
    def period_s(self):    return self.scheduler.gait.period_s
    @property
    def t_stance_s(self):  return self._active_gait().stance_s
    @property
    def v_max_mm_s(self):  return 2.0 * self._active_gait().max_reach_mm / self._active_gait().stance_s