from typing import List

import numpy as np

from .state_estimator import rot_from_rpy
from .gait import *
from .mpc import State
from .util import leg_to_body_frame

from .leg import Leg, LegState
from .leg_config import *
from .movement import FK, LegDriver

MM = 1e-3
G = 9.81


def _m(v: Vec3) -> np.ndarray: return np.array([v.x, v.y, v.z]) * MM

class LegController:
    """Drives the four legs from a scheduler (single source of truth for contact).
    The MPC reads the same scheduler through contact_table(), so legs and MPC never disagree.

        swing  : Cartesian PD on the foot (leg frame)     tau = J^T (Kp e + Kd de) + gravity
        stance : MPC ground force applied through the leg  tau = J^T (-R_bw^T f) - Kd_st qd + gravity
                 (ramped in from a static weight share)

    The scheduler is the event-driven GaitScheduler (controlled fall): feed the measured
    per-foot contact into update(foot_loaded=...).

    Landing points use capture-point feedback:
        fb = k_dcm (v - v_des)/w - k_acc a/w^2,   w = sqrt(g / z)
    Forward walking only: the body command is a single forward speed (mm/s).
    """

    def __init__(self, model, data, gait: Gait = STAND, moving_gait: Gait = WALK,
                 mass_kg: float = 12.0, scheduler=None):
        self.legs: List[Leg] = [Leg(i) for i in range(4)]
        self.driver = LegDriver(model, data)

        self.scheduler = scheduler if scheduler is not None else GaitScheduler(gait)
        self.moving_gait: Gait = gait if not gait.is_stand else (moving_gait if not moving_gait.is_stand else WALK)

        self.a_v_mm_s2 = 300.0
        self._cmd = 0.0                      # requested forward speed, mm/s
        self._v = 0.0                        # achieved forward speed
        self._v_geom = 0.0                   # speed that defines step length

        self._state = State()

        # --- torque control ---
        self.mass_kg = mass_kg               # set to mpc.cfg.mass (static weight share)
        self.kp_swing = 1000.0               # N/m
        self.kd_swing = 10.0                 # N s/m
        self.kd_stance = 0.05                # Nm s/rad
        self.tau_max_nm = 6.0                # motor torque limit
        self.gravity_comp = True             # add data.qfrc_bias in swing AND stance (sim only)
        self._f_world = np.zeros((4, 3))     # latest MPC ground forces on the feet, world frame
        self._force_ramp = 0.0               # 0 = static weight share, 1 = full MPC force
        self.last_tau = np.zeros((4, 3))     # debug (after clipping)
        self.last_tau_raw = np.zeros((4, 3)) # debug (before clipping, shows saturation)

        self.kp_stance = 1000.0          # N/m  start here, tune against pitch drift
        self.kd_stance_cart = 10.0       # N s/m
        self.f_imp_max_n = 15.0          # cap on the impedance force per leg (protects the 6 Nm budget)
        self.z_des_m = 0.20              # set from Core
        self._planted_w = np.zeros((4, 3))
        self._was_grounded = [False] * 4

        # --- neutral-pose hold (active until the MPC force ramp completes) ---
        self.hold_neutral = True             # start by holding the init_joints / neutral pose
        self.kp_hold = 300.0                # N/m   Cartesian stiffness toward the neutral foot position
        self.kd_hold = 5.0                  # N s/m

        # --- capture-point landing feedback ---
        self.k_dcm = 1.0                     # velocity-error gain (x 1/w)
        self.k_acc = 0.0                     # MPC-acceleration term; start at 0, raise toward 1
        self._fb = np.zeros(2)               # low-passed feedback, mm (heading frame)
        self.fb_lp = 0.1                     # low-pass weight per tick

    # --------------------------- commands ---------------------------
    def set_pose_target(self, z_m: float) -> None:
        self.z_des_m = z_m
        
    def set_body_command(self, v_mm_s: float) -> None:
        self._cmd = v_mm_s

    def body_speed(self) -> float:
        """Achieved forward speed (mm/s) the stance feet are producing now."""
        return self._v

    def request_gait(self, gait: Gait) -> None:
        """Queue a gait. Applied at the next cycle boundary (immediately from STAND)."""
        if not gait.is_stand:
            self.moving_gait = gait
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
        if self._force_ramp >= 1.0:          # MPC fully in charge: neutral hold is done for good
            self.hold_neutral = False

    # --------------------------- queries ---------------------------
    def stance_flags(self) -> List[bool]:
        """Per-leg stance state (True = foot on the ground) -- estimator input."""
        return [leg.is_grounded() for leg in self.legs]

    def get_swing_leg(self) -> int:
        for i, leg in enumerate(self.legs):
            if not leg.is_grounded():
                return i
        return -1

    def contact_table(self, n: int, dt: float) -> List[List[bool]]:
        return [self.scheduler.contact_at((k + 0.5) * dt) for k in range(n)]

    def swing_time_remaining_s(self, i: int) -> float:
        return self.legs[i].swing_time_remaining_s()

    def max_overdue_s(self) -> float:
        """How late the current swing foot is (0 for clock-driven schedulers)."""
        return max(self.scheduler.overdue_s(i) for i in range(4))

    # --------------------------- update ---------------------------
    def update(self, dt_s: float, state: State | None = None, foot_loaded=None) -> None:
        """Call EVERY physics / control tick, after the estimator update (state = estimator state).
        foot_loaded: optional (4,) bools of MEASURED foot contact (needed by the scheduler)."""
        if state is not None:
            self._state = state

        self.scheduler.advance(dt_s, foot_loaded)
        self._update_speed(dt_s)
        self._update_landing_feedback()

        step_h = self.scheduler.gait.step_height_mm
        q_meas: List[Theta3] = []
        qd_meas: List[np.ndarray] = []

        # 1) foot trajectories, from the measured feet
        for i in range(4):
            q = self.driver.get_angles(i)
            q_meas.append(q)
            qd_meas.append(self.driver.get_velocities(i))
            p_meas = FK.solve_servo(i, q, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM)

            in_stance, progress = self.scheduler.leg_phase(i)
            swing_s = self.scheduler.swing_s_for(i)
            self.legs[i].update(in_stance, progress, swing_s, step_h, p_meas,
                                self.scheduler.overdue_s(i))

        s = self._state
        R_bw = rot_from_rpy(np.array([s.roll, s.pitch, s.yaw]))
        for i, leg in enumerate(self.legs):
            g = leg.is_grounded()
            if g and not self._was_grounded[i]:                      # touchdown: latch planted point
                foot_b = _m(leg_to_body_frame(i, leg.get_current_leg_pos()))
                self._planted_w[i] = s.pos + R_bw @ foot_b
            self._was_grounded[i] = g

        # 2) torques, once every leg state is final for this tick
        R_bw = rot_from_rpy(np.array([self._state.roll, self._state.pitch, self._state.yaw]))
        n_st = max(sum(1 for leg in self.legs if leg.is_grounded()), 1)
        for i in range(4):
            tau = self._leg_torque(i, q_meas[i], qd_meas[i], R_bw, n_st)
            self.last_tau[i] = tau
            self.driver.set_torques(i, tau)

    # --------------------------- landing feedback ---------------------------
    def _update_landing_feedback(self) -> None:
        """Capture-point foot placement: fb = k_dcm (v - v_des)/w - k_acc a/w^2 (heading frame, mm)."""
        s = self._state
        w = np.sqrt(G / max(float(s.pos[2]), 0.03))
        c, sn = np.cos(s.yaw), np.sin(s.yaw)
        Rt = np.array([[c, sn], [-sn, c]])                              # world -> heading frame
        v = Rt @ np.asarray(s.linear_vel[:2], dtype=float)
        a = Rt @ (self._f_world[:, :2].sum(axis=0) / self.mass_kg)      # MPC horizontal acceleration
        v_des = np.array([self._v * MM, 0.0])
        fb = (self.k_dcm * (v - v_des) / w - self.k_acc * a / w ** 2) / MM
        self._fb += self.fb_lp * (fb - self._fb)                        # estimator velocity is noisy
        for leg in self.legs:
            leg.set_velocity_feedback(self._fb[0], self._fb[1])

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
        else:
            f_static = np.array([0.0, 0.0, self.mass_kg * G / n_st])
            f_w = (1.0 - self._force_ramp) * f_static + self._force_ramp * self._f_world[i]
            F = -(R_bw.T @ f_w)                                      # feedforward: leg pushes ground with -f

            s = self._state
            c, sn = np.cos(s.yaw), np.sin(s.yaw)
            Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
            com_des = np.array([s.pos[0], s.pos[1], self.z_des_m])   # no x/y stiffness (controlled fall)
            p_des_b = Rz.T @ (self._planted_w[i] - com_des)          # level attitude, desired height
            p_b = _m(leg_to_body_frame(i, leg.get_current_leg_pos()))
            v_b = J @ qd                                             # foot velocity, body axes

            F_imp = self.kp_stance * (p_des_b - p_b) - self.kd_stance_cart * v_b
            n = np.linalg.norm(F_imp)
            if n > self.f_imp_max_n:
                F_imp *= self.f_imp_max_n / n

            # impedance fades in as the MPC takes over; neutral hold fades out
            w_imp = self._force_ramp
            F = F + w_imp * F_imp
            tau = J.T @ F - self.kd_stance * qd                      # small joint damping for stability

            if self.hold_neutral:                                    # startup only, planted point doesn't exist yet
                w = 1.0 - self._force_ramp
                p_nom = _m(Offset.neutral_foot_pos_lf[i])
                p = _m(leg.get_current_leg_pos())
                tau = tau + w * (J.T @ (self.kp_hold * (p_nom - p) - self.kd_hold * v_b))

        # leg link weight (sim only; on hardware replace with a gravity model) -- stance too,
        # otherwise the leg's own weight adds to the real ground force
        if self.gravity_comp:
            tau = tau + self.driver.get_bias(i)

        self.last_tau_raw[i] = tau
        return np.clip(tau, -self.tau_max_nm, self.tau_max_nm)

    # --------------------------- kinematic helpers ---------------------------
    def foot_positions_body(self) -> List[Vec3]:
        """MEASURED foot positions, body frame, mm. Used by the estimator and MPC."""
        return [leg_to_body_frame(i, self.legs[i].get_current_leg_pos()) for i in range(4)]

    def landing_targets_body(self) -> List[Vec3]:
        """Committed landing target while swinging, nominal (with feedback) otherwise."""
        return [leg_to_body_frame(i, self.legs[i].get_landing_pos()) for i in range(4)]

    # --------------------------- speed / step geometry ---------------------------
    def _active_gait(self) -> Gait:
        g = self.scheduler.gait
        return self.moving_gait if g.is_stand else g

    def _stopping(self) -> bool:
        p = self.scheduler.pending
        return (not self.scheduler.gait.is_stand) and p is not None and p.is_stand

    def _limit(self, v: float, gait: Gait) -> float:
        """Clamp forward speed to [0, v_max] so no foot exceeds the gait's reach."""
        return min(max(v, 0.0), gait.v_max_mm_s)

    def _update_speed(self, dt_s: float) -> None:
        g = self._active_gait()

        if self.scheduler.gait.is_stand:
            self._v = 0.0
            self._v_geom = self._limit(self._cmd, g)           # so the first swing lands correctly
        elif self._stopping():
            pass                                               # hold last speed until the cycle ends
        else:
            vc = self._limit(self._cmd, g)
            self._v_geom = vc
            self._v += max(-self.a_v_mm_s2 * dt_s, min(self.a_v_mm_s2 * dt_s, vc - self._v))

        # gait period follows the target velocity (stance_s = L / v); the base step length stays at
        # L until the period saturates. The Raibert feedback in _update_landing_feedback modifies
        # the landing point with the velocity error. The stance sweep itself is produced by the
        # body moving over planted feet.
        self.scheduler.set_period(g.period_for(self._v_geom))
        step_x = g.step_for(self._v_geom)
        for leg in self.legs:
            leg.set_step(step_x)
            leg.set_reach(g.max_reach_mm)

    # ------------------------------------------------------------------
    @property
    def period_s(self):    return self.scheduler.period
    @property
    def t_stance_s(self):  return self._active_gait().duty * self.scheduler.period
    @property
    def v_max_mm_s(self):  return self._active_gait().v_max_mm_s