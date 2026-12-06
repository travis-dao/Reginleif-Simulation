from typing import List

import numpy as np

from .state_estimator import rot_from_rpy
from .mpc import State, rot_z
from .util import leg_to_body_frame
from .leg_config import *
from .movement import FK, LegDriver

MM = 1e-3
G = 9.81


def _m(v: Vec3) -> np.ndarray: return np.array([v.x, v.y, v.z]) * MM


class LegController:
    """Stance legs (set by the ContactScheduler):
        tau = J^T ( -R_bw^T f_mpc  +  Kp (p_nom - p) - Kd v )  - Kd_joint qd + gravity
    Swing legs (world-frame reference from the SwingPlanner, no ground force):
        tau = J^T ( Kp_sw (p_des - p) + Kd_sw (v_des - v) )  - Kd_joint qd + gravity

    f_mpc is the MPC ground force (blended in from a static weight share by the ramp).
    p_nom is the neutral foot position in the leg frame, shifted in z by the height command
    so that the legs themselves move the body to the commanded height.
    """

    def __init__(self, model, data, mass_kg: float = 12.0, z_neutral_m: float = 0.20,
                 com_offset_m=(0.0, 0.0, 0.0)):
        self.driver = LegDriver(model, data)
        # true CoM minus the body-frame origin, in the body frame (m). Every foot vector handed to
        # the estimator / MPC / hold is taken relative to the CoM, so state.pos is the CoM.
        self.c_body_m = np.asarray(com_offset_m, dtype=float).reshape(3)
        self.mass_kg = mass_kg               # set to mpc.cfg.mass
        self.z_neutral_m = z_neutral_m       # body height at which Offset.neutral_foot_pos_lf is valid
        self.z_des_m = z_neutral_m           # commanded body height (set via set_height)
        self.roll_des = 0.0                  # commanded body attitude, rad (set via set_attitude)
        self.pitch_des = 0.0

        self.kp_hold = 300.0                 # N/m   Cartesian stiffness toward the nominal foot position
        self.kd_hold = 5.0                   # N s/m
        self.kp_swing = 500.0                # N/m   swing foot tracking (tune up if the foot lags)
        self.kd_swing = 5.0                  # N s/m
        self.kp_walk = 300.0                 # N/m   walking stance xy: foot anchored in the world, tracked vs the reference pose
        self.kp_walk_z = 400.0               # N/m   walking stance z: legs hold the reference height / attitude
        self.walk_err_max_m = 0.05           # per-axis clamp on the walking-stance position error
        self.kd_joint = 0.05                 # Nm s/rad
        self.tau_max_nm = 6.0
        self.gravity_comp = True             # data.qfrc_bias (sim only; model it on hardware)

        self._state = State()
        self._f_world = np.zeros((4, 3))     # MPC ground forces on the feet, world frame
        self._force_ramp = 0.0               # 0 = static weight share, 1 = full MPC force
        self._f_push_w = np.zeros((4, 3))    # StancePlanner feed-forward push force (world), faded out by the ramp
        self._stance = [True] * 4            # set by the ContactScheduler
        self.nom_offset_xy = np.zeros((4, 2))  # per-leg shift of the nominal foot (body frame, m); grows with each step
        self._com_shift_w = np.zeros(2)      # commanded CoM shift from the base hold position, world xy
        self._swing_p_w = np.zeros((4, 3))   # swing foot reference, world frame [m]
        self._swing_v_w = np.zeros((4, 3))   # [m/s]
        self._walk_ref = None                # (com_ref_xy, com_ref_vel_xy, anchors_w) while walking, else None

        self._foot_lf = [FK.solve_servo(i, self.driver.get_angles(i), BODY_COXA_X_MM,
                                        FEMUR_LENGTH_MM, TIBIA_LENGTH_MM) for i in range(4)]
        self.last_tau = np.zeros((4, 3))
        self.last_tau_raw = np.zeros((4, 3))

    # --------------------------- commands ---------------------------
    def set_height(self, z_m: float) -> None:
        self.z_des_m = z_m

    def set_attitude(self, roll_rad: float, pitch_rad: float) -> None:
        self.roll_des = roll_rad
        self.pitch_des = pitch_rad

    def set_mpc_forces(self, f_world: np.ndarray, ramp: float) -> None:
        """Latest MPC ground-reaction forces (4,3), world frame, force of the ground ON the foot.
        Held between solves; rotated into the body frame every control tick."""
        self._f_world = np.asarray(f_world, dtype=float).reshape(4, 3).copy()
        self._force_ramp = float(min(max(ramp, 0.0), 1.0))

    def set_stance_push(self, f_world: np.ndarray) -> None:
        """Feed-forward push (4,3), world frame, force of the ground ON each stance foot (from the
        StancePlanner). Active while the MPC force is still ramping in: weight (1 - ramp)."""
        self._f_push_w = np.asarray(f_world, dtype=float).reshape(4, 3).copy()

    def set_walk_ref(self, com_ref_xy, com_ref_vel_xy, anchors_w) -> None:
        """Walking: CoM reference (world xy pos / vel) and the world position each stance foot was
        planted at. The stance foot is held at anchor - com_ref (so it sweeps back at the commanded
        velocity) and the damping term is taken about that sweep instead of about zero."""
        self._walk_ref = (np.asarray(com_ref_xy, dtype=float).reshape(2).copy(),
                          np.asarray(com_ref_vel_xy, dtype=float).reshape(2).copy(),
                          np.asarray(anchors_w, dtype=float).reshape(4, 3).copy())

    def clear_walk_ref(self) -> None:
        self._walk_ref = None

    def set_contact(self, flags) -> None:
        self._stance = [bool(f) for f in flags]

    def set_com_shift(self, shift_xy_world: np.ndarray) -> None:
        """CoM is being moved by this much (world xy): stance feet are fixed in the world, so their
        body-frame nominal moves by -shift (otherwise the hold spring fights the weight shift)."""
        self._com_shift_w = np.asarray(shift_xy_world, dtype=float).reshape(2).copy()

    def set_swing_refs(self, p_world: np.ndarray, v_world: np.ndarray) -> None:
        """World-frame foot position/velocity references (4,3); only the swing legs' rows are used."""
        self._swing_p_w = np.asarray(p_world, dtype=float).reshape(4, 3).copy()
        self._swing_v_w = np.asarray(v_world, dtype=float).reshape(4, 3).copy()

    # --------------------------- queries ---------------------------
    def stance_flags(self) -> List[bool]:
        return list(self._stance)

    def foot_positions_body(self) -> List[Vec3]:
        """MEASURED foot positions, body frame, mm (estimator + MPC)."""
        c = self.c_body_m / MM
        out = []
        for i in range(4):
            p = leg_to_body_frame(i, self._foot_lf[i])
            out.append(Vec3(p.x - c[0], p.y - c[1], p.z - c[2]))
        return out

    def nominal_foot_body_m(self, i: int) -> np.ndarray:
        """Level-body nominal foot position, CoM-relative, body axes [m], at the commanded height."""
        return _m(leg_to_body_frame(i, Offset.neutral_foot_pos_lf[i])) - self.c_body_m \
            + np.array([self.nom_offset_xy[i, 0], self.nom_offset_xy[i, 1], self.z_neutral_m - self.z_des_m])

    # --------------------------- update ---------------------------
    def update(self, dt_s: float, state: State | None = None) -> None:
        """Call EVERY control tick, after the estimator update."""
        if state is not None:
            self._state = state

        s = self._state
        R_bw = rot_from_rpy(np.array([s.roll, s.pitch, s.yaw]))

        for i in range(4):
            q = self.driver.get_angles(i)
            qd = self.driver.get_velocities(i)
            self._foot_lf[i] = FK.solve_servo(i, q, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM)
            tau = self._leg_torque(i, q, qd, R_bw)
            self.last_tau[i] = tau
            self.driver.set_torques(i, tau)

    # --------------------------- torque ---------------------------
    def _leg_torque(self, i: int, q: Theta3, qd: np.ndarray, R_bw: np.ndarray) -> np.ndarray:
        # J: d(foot pos [m], leg frame) / d(servo angle [rad]); leg-frame axes == body axes
        J = FK.jacobian_servo(i, q, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM) * MM
        p = _m(leg_to_body_frame(i, self._foot_lf[i])) - self.c_body_m   # foot, body frame, CoM-relative
        v = J @ qd

        if not self._stance[i]:
            F = self._swing_force(i, p, v, R_bw)
        else:
            n_st = max(1, sum(self._stance))
            f_static = np.array([0.0, 0.0, self.mass_kg * G / n_st])
            f_w = (1.0 - self._force_ramp) * (f_static + self._f_push_w[i]) + self._force_ramp * self._f_world[i]
            F_ff = -(R_bw.T @ f_w)                   # the leg pushes the ground with -f

            # Nominal foot position in the body frame for the commanded pose (see nominal_foot_body_m);
            # a tilted body sees the planted foot at R_att^T d.
            d = self.nominal_foot_body_m(i) - rot_z(self._state.yaw).T @ np.array([self._com_shift_w[0], self._com_shift_w[1], 0.0])
            R_att = rot_from_rpy(np.array([self.roll_des, self.pitch_des, 0.0]))
            p_nom = R_att.T @ d
            F = F_ff + self.kp_hold * (p_nom - p) * (1.0 - self._force_ramp) - self.kd_hold * v
            if self._walk_ref is not None:
                # Walking: planted foot, body advancing -> in the body frame the foot should sweep
                # back at the reference velocity. The plain damping above resists exactly that sweep,
                # so replace it with damping about the sweep velocity.
                # The position term is a pose impedance: where the planted foot SHOULD be seen from
                # the REFERENCE body pose (commanded roll/pitch, commanded height, CoM reference xy).
                # With the measured attitude / height here, a pitched-up or sagging body would be
                # invisible to the spring; with the reference pose, each stance leg pushes the body
                # back toward it (and the sweep toward the reference is enforced, not just hoped for).
                s = self._state
                ref_xy, vref_xy, anchors = self._walk_ref
                R_ref = rot_from_rpy(np.array([self.roll_des, self.pitch_des, s.yaw]))
                com_ref = np.array([ref_xy[0], ref_xy[1], self.z_des_m])
                p_des = R_ref.T @ (anchors[i] - com_ref)
                w_b = R_bw.T @ s.angular_vel
                v_des = R_bw.T @ np.array([-vref_xy[0], -vref_xy[1], 0.0]) - np.cross(w_b, p_des)
                e = np.clip(p_des - p, -self.walk_err_max_m, self.walk_err_max_m)
                kp = np.array([self.kp_walk, self.kp_walk, self.kp_walk_z])
                F = F_ff + kp * e + self.kd_hold * (v_des - v)

        tau = J.T @ F - self.kd_joint * qd
        if self.gravity_comp:
            tau = tau + self.driver.get_bias(i)

        self.last_tau_raw[i] = tau
        return np.clip(tau, -self.tau_max_nm, self.tau_max_nm)

    def _swing_force(self, i: int, p: np.ndarray, v: np.ndarray, R_bw: np.ndarray) -> np.ndarray:
        """Cartesian PD in the body frame toward the world-frame swing reference.
        p_b = R^T (p_w - com);  dp_b/dt = R^T (v_w - v_com) - w_b x p_b."""
        s = self._state
        p_des = R_bw.T @ (self._swing_p_w[i] - s.pos)
        w_b = R_bw.T @ s.angular_vel
        v_des = R_bw.T @ (self._swing_v_w[i] - s.linear_vel) - np.cross(w_b, p_des)

        return self.kp_swing * (p_des - p) + self.kd_swing * (v_des - v)