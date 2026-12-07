from typing import List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np

from .util.frame import leg_to_body_frame, rot_from_rpy, vec3_mm_to_np_m
from .util.leg_config import *
from .util.kinematics import FK, LegDriver
from .util.const import *
from .mpc import State

def _z4(): return np.zeros((4, 3))

@dataclass
class LegCommand:
    """Everything Core tells the LegController. Core writes it, the LegController only reads it.
    Arrays are world frame unless noted; set them fresh each tick (or copy) rather than mutating."""
    z_des_m: float = 0.20                                  # commanded body height (slewed by Core)
    roll_des: float = 0.0                                  # commanded body attitude, rad (slewed by Core)
    pitch_des: float = 0.0
    stance: np.ndarray = field(default_factory=lambda: np.ones(4, dtype=bool))   # effective contact (ContactScheduler)
    f_world: np.ndarray = field(default_factory=_z4)       # MPC ground force ON each foot, held between solves
    force_ramp: float = 0.0                                # 0 = static weight share, 1 = full MPC force
    com_shift_w: np.ndarray = field(default_factory=lambda: np.zeros(2))   # CoM shift from the hold position, xy
    swing_p_w: np.ndarray = field(default_factory=_z4)     # swing foot reference [m]; only swing rows are used
    swing_v_w: np.ndarray = field(default_factory=_z4)     # [m/s]
    # walking: (com_ref_xy, com_ref_vel_xy, anchors_w (4,3)) = CoM reference and the world position each
    # stance foot was planted at; the foot is held at anchor - com_ref so it sweeps back at the reference
    # velocity, and damping is taken about that sweep. None when not walking.
    walk_ref: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None


class LegController:
    """Stance legs (set by the ContactScheduler):
        tau = J^T ( -R_bw^T f_mpc  +  Kp (p_nom - p) - Kd v )  - Kd_joint qd + gravity
    Swing legs (world-frame reference from the SwingPlanner, no ground force):
        tau = J^T ( Kp_sw (p_des - p) + Kd_sw (v_des - v) )  - Kd_joint qd + gravity

    f_mpc is the MPC ground force (blended in from a static weight share by the ramp).
    p_nom is the neutral foot position in the leg frame, shifted in z by the height command
    so that the legs themselves move the body to the commanded height.
    """

    def __init__(self, model, data, mass_kg: float = 12.0, z_neutral_m: float = 0.20, com_offset_m=(0.0, 0.0, 0.0)):
        self.driver = LegDriver(model, data)
        # true CoM minus the body-frame origin, in the body frame (m). Every foot vector handed to
        # the estimator / MPC / hold is taken relative to the CoM, so state.pos is the CoM.
        self.c_body_m = np.asarray(com_offset_m, dtype=float).reshape(3)
        self.mass_kg = mass_kg               # set to mpc.cfg.mass
        self.z_neutral_m = z_neutral_m       # body height at which Offset.neutral_foot_pos_lf is valid
        self.cmd = LegCommand(z_des_m=z_neutral_m)   # default command; Core shares this object (or passes its own to update)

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
        self.nom_offset_xy = np.zeros((4, 2))  # per-leg shift of the nominal foot (body frame, m); grows with each step

        self._foot_lf = [FK.solve_servo(i, self.driver.get_angles(i), BODY_COXA_X_MM,
                                        FEMUR_LENGTH_MM, TIBIA_LENGTH_MM) for i in range(4)]
        self.last_tau = np.zeros((4, 3))
        self.last_tau_raw = np.zeros((4, 3))

    # --------------------------- queries ---------------------------
    def stance_flags(self) -> List[bool]:
        return [bool(f) for f in self.cmd.stance]

    def foot_positions_body(self) -> List[Vec3]:
        """MEASURED foot positions, body frame, mm (estimator + MPC)."""
        c = self.c_body_m * M_TO_MM
        out = []
        for i in range(4):
            p = leg_to_body_frame(i, self._foot_lf[i])
            out.append(Vec3(p.x - c[0], p.y - c[1], p.z - c[2]))
        return out

    def nominal_foot_body_m(self, i: int) -> np.ndarray:
        """Level-body nominal foot position, CoM-relative, body axes [m], at the commanded height."""
        return vec3_mm_to_np_m(leg_to_body_frame(i, Offset.neutral_foot_pos_lf[i])) - self.c_body_m + np.array([self.nom_offset_xy[i, 0], self.nom_offset_xy[i, 1], self.z_neutral_m - self.cmd.z_des_m])

    # --------------------------- update ---------------------------
    def update(self, dt_s: float, state: State | None = None, cmd: LegCommand | None = None) -> None:
        """Call EVERY control tick, after the estimator update."""
        if state is not None:
            self._state = state
        if cmd is not None:
            self.cmd = cmd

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
        J = FK.jacobian_servo(i, q, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM) * MM_TO_M
        p = vec3_mm_to_np_m(leg_to_body_frame(i, self._foot_lf[i])) - self.c_body_m
        v = J @ qd

        F = self._stance_force(i, p, v, R_bw) if self.cmd.stance[i] \
            else self._swing_force(i, p, v, R_bw)

        tau = J.T @ F - self.kd_joint * qd
        if self.gravity_comp:
            tau = tau + self.driver.get_bias(i)
        self.last_tau_raw[i] = tau
        return np.clip(tau, -self.tau_max_nm, self.tau_max_nm)

    def _stance_force(self, i: int, p: np.ndarray, v: np.ndarray, R_bw: np.ndarray) -> np.ndarray:
        s, c = self._state, self.cmd
        ramp = c.force_ramp

        # feed-forward: leg pushes the ground with -f (static weight share fades into the MPC force)
        f_static = np.array([0.0, 0.0, self.mass_kg * G / max(1, int(c.stance.sum()))])
        F_ff = -(R_bw.T @ ((1.0 - ramp) * f_static + ramp * c.f_world[i]))

        if c.walk_ref is None:
            # hold: nominal foot for the commanded pose, spring fades out as the MPC force fades in
            d = self.nominal_foot_body_m(i) - rot_from_rpy(np.array([0.0, 0.0, s.yaw])).T @ np.array([*c.com_shift_w, 0.0])
            p_des = rot_from_rpy(np.array([c.roll_des, c.pitch_des, 0.0])).T @ d
            v_des = np.zeros(3)
            kp = np.full(3, self.kp_hold * (1.0 - ramp))
            lim = np.inf
        else:
            # walk: pose impedance about the reference body pose; foot sweeps back at the reference velocity
            ref_xy, vref_xy, anchors = c.walk_ref
            R_ref = rot_from_rpy(np.array([c.roll_des, c.pitch_des, s.yaw]))
            p_des = R_ref.T @ (anchors[i] - np.array([*ref_xy, c.z_des_m]))
            w_b = R_bw.T @ s.angular_vel
            v_des = R_bw.T @ np.array([-vref_xy[0], -vref_xy[1], 0.0]) - np.cross(w_b, p_des)
            kp = np.array([self.kp_walk, self.kp_walk, self.kp_walk_z])
            lim = self.walk_err_max_m

        e = np.clip(p_des - p, -lim, lim)
        return F_ff + kp * e + self.kd_hold * (v_des - v)

    def _swing_force(self, i: int, p: np.ndarray, v: np.ndarray, R_bw: np.ndarray) -> np.ndarray:
        """Cartesian PD in the body frame toward the world-frame swing reference.
        p_b = R^T (p_w - com);  dp_b/dt = R^T (v_w - v_com) - w_b x p_b."""
        s, c = self._state, self.cmd
        p_des = R_bw.T @ (c.swing_p_w[i] - s.pos)
        w_b = R_bw.T @ s.angular_vel
        v_des = R_bw.T @ (c.swing_v_w[i] - s.linear_vel) - np.cross(w_b, p_des)

        return self.kp_swing * (p_des - p) + self.kd_swing * (v_des - v)