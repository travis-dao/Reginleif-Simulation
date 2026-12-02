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
    """Drives the four legs from a GaitScheduler (single source of truth for contact).
    The MPC reads the same scheduler through contact_table(), so legs and MPC never disagree.

        swing  : Cartesian PD on the foot (leg frame)     tau = J^T (Kp e + Kd de) + gravity
        stance : MPC ground force applied through the leg  tau = J^T (-R_bw^T f) - Kd_st qd
                 (ramped in from a static weight share)

    Forward walking only: the body command is a single forward speed (mm/s).
    """

    def __init__(self, model, data, gait: Gait = STAND, moving_gait: Gait = WALK, mass_kg: float = 12.0):
        self.legs: List[Leg] = [Leg(i) for i in range(4)]
        self.driver = LegDriver(model, data)

        self.scheduler = GaitScheduler(gait)
        self.moving_gait: Gait = gait if not gait.is_stand else (moving_gait if not moving_gait.is_stand else WALK)

        self.a_v_mm_s2 = 300.0
        self._cmd = 0.0                      # requested forward speed, mm/s
        self._v = 0.0                        # achieved forward speed
        self._v_geom = 0.0                   # speed that defines step length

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

        # --- neutral-pose hold (active until the MPC force ramp completes) ---
        self.hold_neutral = True             # start by holding the init_joints / neutral pose
        self.kp_hold = 300.0                # N/m   Cartesian stiffness toward the neutral foot position
        self.kd_hold = 5.0                  # N s/m

    # --------------------------- commands ---------------------------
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

    # --------------------------- update ---------------------------
    def update(self, dt_s: float, state: State | None = None) -> None:
        """Call EVERY physics / control tick, after the estimator update (state = estimator state)."""
        if state is not None:
            self._state = state

        self.scheduler.advance(dt_s)
        self._update_speed(dt_s)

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
            self.legs[i].update(in_stance, progress, swing_s, step_h, p_meas)

        # 2) torques, once every leg state is final for this tick
        R_bw = rot_from_rpy(np.array([self._state.roll, self._state.pitch, self._state.yaw]))
        n_st = max(sum(1 for leg in self.legs if leg.is_grounded()), 1)
        for i in range(4):
            tau = self._leg_torque(i, q_meas[i], qd_meas[i], R_bw, n_st)
            self.last_tau[i] = tau
            self.driver.set_torques(i, tau)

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
            if self.gravity_comp:
                tau = tau + self.driver.get_bias(i)

            # hold the neutral foot position (leg frame); fades out as the MPC takes over
            if self.hold_neutral:
                w = 1.0 - self._force_ramp
                p = _m(leg.get_current_leg_pos())
                p_nom = _m(Offset.neutral_foot_pos_lf[i])
                F_hold = self.kp_hold * (p_nom - p) - self.kd_hold * (J @ qd)
                tau = tau + w * (J.T @ F_hold)

        return np.clip(tau, -self.tau_max_nm, self.tau_max_nm)

    # --------------------------- kinematic helpers ---------------------------
    def foot_positions_body(self) -> List[Vec3]:
        """MEASURED foot positions, body frame, mm. Used by the estimator and MPC."""
        return [leg_to_body_frame(i, self.legs[i].get_current_leg_pos()) for i in range(4)]

    def landing_targets_body(self) -> List[Vec3]:
        return [leg_to_body_frame(i, self.legs[i].get_nominal_landing_pos()) for i in range(4)]

    # --------------------------- speed / step geometry ---------------------------
    def _active_gait(self) -> Gait:
        g = self.scheduler.gait
        return self.moving_gait if g.is_stand else g

    def _stopping(self) -> bool:
        p = self.scheduler.pending
        return (not self.scheduler.gait.is_stand) and p is not None and p.is_stand

    def _limit(self, v: float, gait: Gait) -> float:
        """Clamp forward speed to [0, v_max] so no foot exceeds the gait's reach."""
        v_max = 2.0 * gait.max_reach_mm / gait.stance_s
        return min(max(v, 0.0), v_max)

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

        # only the step length matters to the legs (landing targets); the stance sweep is
        # produced by the body moving over planted feet
        step_x = self._v_geom * g.stance_s
        for leg in self.legs:
            leg.set_step(step_x)

    # ------------------------------------------------------------------
    @property
    def period_s(self):    return self.scheduler.gait.period_s
    @property
    def t_stance_s(self):  return self._active_gait().stance_s
    @property
    def v_max_mm_s(self):  return 2.0 * self._active_gait().max_reach_mm / self._active_gait().stance_s