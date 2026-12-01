from typing import List, Optional
import math

import numpy as np

from movement.motion.gait import Gait, GaitScheduler, STAND, WALK
from movement.motion.mpc import State
from movement.motion.state_estimator import rot_from_rpy

from .leg import Leg, LegState
from .leg_config import (BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM, Offset, Theta3, Vec3)
from .movement import FK, LegDriver

MM = 1e-3
G = 9.81


def leg_to_body_frame(leg: int, foot_pos_lf: Vec3) -> Vec3: return Offset.leg_base_pos_bf[leg] + foot_pos_lf
def body_to_leg_frame(leg: int, foot_pos_bf: Vec3) -> Vec3: return foot_pos_bf - Offset.leg_base_pos_bf[leg]
def _m(v: Vec3) -> np.ndarray: return np.array([v.x, v.y, v.z]) * MM


class LegController:
    """Drives the four legs from a GaitScheduler (single source of truth for contact).
    The MPC reads the same scheduler through contact_table(), so legs and MPC never disagree.

        swing  : Cartesian PD on the foot (leg frame)     tau = J^T (Kp e + Kd de) + gravity
        stance : MPC ground force applied through the leg  tau = J^T (-R_bw^T f) - Kd_st qd
                 (ramped in from a static weight share)
    """

    def __init__(self, model, data, gait: Gait = STAND, moving_gait: Gait = WALK, mass_kg: float = 12.0):
        self.legs: List[Leg] = [Leg(i) for i in range(4)]
        self.driver = LegDriver(model, data)

        self.scheduler = GaitScheduler(gait)
        self.moving_gait: Gait = gait if not gait.is_stand else (moving_gait if not moving_gait.is_stand else WALK)

        self._nom_bf = [leg_to_body_frame(i, Offset.neutral_foot_pos_lf[i]) for i in range(4)]
        self.max_step_y_mm = 100.0
        self.a_v_mm_s2 = 300.0
        self.a_w_rad_s2 = 0.5
        self._cmd = (0.0, 0.0)               # requested (v mm/s, w rad/s)
        self._v = 0.0                        # achieved sweep twist
        self._w = 0.0
        self._geom = (0.0, 0.0)              # twist that defines step geometry

        self._state = State()

        # --- torque control ---
        self.mass_kg = mass_kg               # set to mpc.cfg.mass (static weight share)
        self.kp_swing = 300.0                # N/m
        self.kd_swing = 8.0                  # N s/m
        self.kd_stance = 0.05                # Nm s/rad
        self.tau_max_nm = 6.0                # motor torque limit
        self.gravity_comp = True             # swing legs: add data.qfrc_bias (sim only)
        self._f_world = np.zeros((4, 3))     # latest MPC ground forces on the feet, world frame
        self._force_ramp = 0.0               # 0 = static weight share, 1 = full MPC force
        self.last_tau = np.zeros((4, 3))     # debug

        # --- recenter-on-stop ---
        self.recenter_enabled = True
        self.recenter_swing_s = 0.35
        self.recenter_step_mm = 20.0
        self.recenter_tol_mm = 10.0
        self._rc_leg = -1
        self._rc_t = 0.0
        self.recenter_min_margin_mm = 15.0
        self.recenter_margin_gain = 0.5
        self.recenter_margin_cap_mm = 40.0
        self.recenter_diag_bonus_mm = 5.0
        self.recenter_com_bf = (0.0, 0.0)
        self._rc_last = -1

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
        return self.scheduler.settled()

    @property
    def current_gait(self) -> Gait:
        return self.scheduler.gait

    def set_mpc_forces(self, f_world: np.ndarray, ramp: float) -> None:
        """Latest MPC ground-reaction forces (4,3), world frame, force of the ground ON the foot.
        Held between solves; the rotation into the body frame is redone every control tick."""
        self._f_world = np.asarray(f_world, dtype=float).reshape(4, 3).copy()
        self._force_ramp = float(min(max(ramp, 0.0), 1.0))

    # --------------------------- queries ---------------------------
    def stance_flags(self) -> List[bool]:
        """Per-leg stance state (True = foot on the ground) -- estimator input.
        Scheduler-driven; swap in a force/contact estimate here if feet land late."""
        return [leg.is_grounded() for leg in self.legs]

    def get_swing_leg(self) -> int:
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
    def update(self, dt_s: float, state: State | None = None) -> None:
        """Call EVERY physics / control tick, after the estimator update (state = estimator state)."""
        if state is not None:
            self._state = state

        self.scheduler.advance(dt_s)
        self._update_twist(dt_s)
        # self._update_recenter(dt_s)

        step_h = self.scheduler.gait.step_height_mm
        rc_landed = False
        q_meas: List[Theta3] = []
        qd_meas: List[np.ndarray] = []

        # 1) foot trajectories, from the measured feet
        for i in range(4):
            q = self.driver.get_angles(i)
            q_meas.append(q)
            qd_meas.append(self.driver.get_velocities(i))
            p_meas = FK.solve_servo(i, q, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM)

            landing = None
            h = step_h
            if i == self._rc_leg:
                rc_landed = self._rc_t >= self.recenter_swing_s
                in_stance = rc_landed
                progress = min(self._rc_t / self.recenter_swing_s, 1.0)
                swing_s = self.recenter_swing_s
                landing = Offset.neutral_foot_pos_lf[i]
                h = self.recenter_step_mm
            else:
                in_stance, progress = self.scheduler.leg_phase(i)
                swing_s = self.scheduler.swing_s_for(i)
            self.legs[i].update(in_stance, progress, swing_s, h, p_meas, landing)

        # 2) torques, once every leg state is final for this tick
        R_bw = rot_from_rpy(np.array([self._state.roll, self._state.pitch, self._state.yaw]))
        n_st = max(sum(1 for leg in self.legs if leg.is_grounded()), 1)
        for i in range(4):
            tau = self._leg_torque(i, q_meas[i], qd_meas[i], R_bw, n_st)
            self.last_tau[i] = tau
            self.driver.set_torques(i, tau)

        if rc_landed:
            self._rc_leg = -1

    # --------------------------- torque computation ---------------------------
    def _leg_torque(self, i: int, q: Theta3, qd: np.ndarray, R_bw: np.ndarray, n_st: int) -> np.ndarray:
        leg = self.legs[i]

        # J: d(foot pos [m], leg frame) / d(servo angle [rad]); leg-frame axes == body axes
        J = FK.jacobian_servo(i, q, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM) * MM

        if leg.leg_state == LegState.SWING:
            p = _m(leg.get_current_leg_pos())
            v = J @ qd
            F = (self.kp_swing * (_m(leg.foot_state.target) - p)
                 + self.kd_swing * (_m(leg.target_vel_mm_s) - v))
            tau = J.T @ F
            if self.gravity_comp:
                tau = tau + self.driver.get_bias(i)
        else:
            # blend static weight share -> MPC force (force of the ground on the foot, world frame)
            f_static = np.array([0.0, 0.0, self.mass_kg * G / n_st])
            f_w = (1.0 - self._force_ramp) * f_static + self._force_ramp * self._f_world[i]
            tau = J.T @ (-(R_bw.T @ f_w)) - self.kd_stance * qd   # the leg pushes the ground with -f

        return np.clip(tau, -self.tau_max_nm, self.tau_max_nm)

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
            return -1e9
        sgn = 1.0 if area > 0.0 else -1.0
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
            return max(cands, key=lambda c: c[2])[0]

        diag = (self._rc_last + 2) % 4 if self._rc_last >= 0 else -1

        def score(c):
            i, err, m = c
            s = err + self.recenter_margin_gain * min(m, self.recenter_margin_cap_mm)
            return s + (self.recenter_diag_bonus_mm if i == diag else 0.0)

        return max(safe, key=score)[0]

    def _update_recenter(self, dt_s: float) -> None:
        """Standing still: lift the most off-centre foot, put it on neutral, repeat.
        In stance the target IS the measured foot, so drift past recenter_tol_mm triggers it.
        If it re-triggers constantly at rest, raise the tolerance or set recenter_enabled=False."""
        if self._rc_leg >= 0:
            self._rc_t += dt_s
            return
        if not (self.recenter_enabled and self.scheduler.settled()):
            return
        if not all(leg.is_grounded() for leg in self.legs):
            return
        worst = self._pick_recenter_leg()
        if worst >= 0:
            print(
                f"Recentering leg {worst}: "
                f"errors = {[round(self._foot_err_mm(i), 1) for i in range(4)]} mm"
            )
            self._rc_leg, self._rc_t = worst, 0.0
            self._rc_last = worst

    def is_recentered(self) -> bool:
        return (self.scheduler.settled() and self._rc_leg < 0 and
                all(self._foot_err_mm(i) <= self.recenter_tol_mm for i in range(4)))

    # --------------------------- kinematic helpers ---------------------------
    def foot_positions_body(self) -> List[Vec3]:
        """MEASURED foot positions, body frame, mm. Used by the estimator and MPC."""
        return [leg_to_body_frame(i, self.legs[i].get_current_leg_pos()) for i in range(4)]

    def landing_targets_body(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].get_nominal_landing_pos()) for i in range(4)]

    # --------------------------- twist / step geometry ---------------------------
    def _active_gait(self) -> Gait:
        g = self.scheduler.gait
        return self.moving_gait if g.is_stand else g

    def _stopping(self) -> bool:
        p = self.scheduler.pending
        return (not self.scheduler.gait.is_stand) and p is not None and p.is_stand

    def _limit(self, v: float, w: float, gait: Gait):
        """Scale (v, w) together (keeps R = v/w) so no foot exceeds the gait's reach / coxa reach."""
        T = gait.stance_s
        span = 2.0 * gait.max_reach_mm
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
            self._v = self._w = 0.0
            self._geom = self._limit(*self._cmd, g)            # so the first swing lands correctly
        elif self._stopping():
            pass                                               # hold last twist until the cycle ends
        else:
            vc, wc = self._limit(*self._cmd, g)
            self._geom = (vc, wc)
            self._v += max(-self.a_v_mm_s2 * dt_s, min(self.a_v_mm_s2 * dt_s, vc - self._v))
            self._w += max(-self.a_w_rad_s2 * dt_s, min(self.a_w_rad_s2 * dt_s, wc - self._w))

        # only the step geometry matters to the legs now (landing targets); the stance sweep is
        # produced by the body moving over planted feet
        vg, wg = self._geom
        T = g.stance_s
        for leg, p in zip(self.legs, self._nom_bf):
            leg.set_step(Vec3((vg - wg * p.y) * T, (wg * p.x) * T, 0.0))

    # ------------------------------------------------------------------
    @property
    def period_s(self):    return self.scheduler.gait.period_s
    @property
    def t_stance_s(self):  return self._active_gait().stance_s
    @property
    def v_max_mm_s(self):  return 2.0 * self._active_gait().max_reach_mm / self._active_gait().stance_s