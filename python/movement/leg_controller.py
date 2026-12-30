from typing import List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np

from .util.frame import leg_to_body_frame, rot_from_rpy, vec3_to_np
from .util.leg_config import *
from .util.kinematics import FK, LegDriver
from .util.const import *
from .util.actuator_config import MAX_TORQUE
from .mpc.mpc import State

def _z4(): return np.zeros((4, 3))

@dataclass
class LegCommand:
    """Everything Core tells the LegController. Core writes it, the LegController only reads it.
    Arrays are world frame unless noted; set them fresh each tick (or copy) rather than mutating."""
    z_des_m: float = 0.0                                  # commanded body height (slewed by Core)
    roll_des: float = 0.0                                  # commanded body attitude, rad (slewed by Core)
    pitch_des: float = 0.0
    yaw_des: float = 0.0          # commanded heading [rad]
    yaw_rate_des: float = 0.0     # commanded yaw rate [rad/s]
    stance: np.ndarray = field(default_factory=lambda: np.ones(4, dtype=bool))   # effective contact (ContactScheduler)
    f_world: np.ndarray = field(default_factory=_z4)       # MPC ground force ON each foot, held between solves
    force_ramp: float = 0.0                                # 0 = static weight share, 1 = full MPC force
    swing_p_w: np.ndarray = field(default_factory=_z4)     # swing foot reference [m]; only swing rows are used
    swing_v_w: np.ndarray = field(default_factory=_z4)     # [m/s]
    # walking: (com_ref_xy, com_ref_vel_xy, anchors_w (4,3)) = CoM reference and the world position each
    # stance foot was planted at; the foot is held at anchor - com_ref so it sweeps back at the reference
    # velocity, and damping is taken about that sweep. None when not walking.
    walk_ref: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    # jumping params
    foot_body_des: Optional[np.ndarray] = None            # (4,3) CoM-relative body-frame foot targets; overrides stance/swing law
    foot_body_gain: Tuple[float, float] = (250.0, 5.0)    # (kp, kd) for the above
    hold_gain_scale: Tuple[float, float] = (1.0, 1.0)     # (kp, kd) multipliers on the hold law

    joint_damp_scale: float = 1.0      # multiplier on kd_joint (jump phases lower it)


import mujoco

class CoMModel:
    """CoM offset in the body frame (CoM minus body origin) from measured joint angles + model masses."""
    def __init__(self, model, body_id: int):
        self.m, self.body_id = model, body_id
        self.d = mujoco.MjData(model)
        mujoco.mj_resetData(model, self.d)
        self.d.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]       # free joint at identity: body axes == world axes

    def __call__(self, joint_qpos: np.ndarray) -> np.ndarray:
        d = self.d
        d.qpos[7:] = joint_qpos                         # all leg + ankle joints, same order as the model
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)                     # fills subtree_com
        return d.subtree_com[self.body_id] - d.xpos[self.body_id]


class LegController:
    """Stance legs (set by the ContactScheduler):
        tau = J^T ( -R_bw^T f_mpc  +  Kp (p_nom - p) - Kd v )  - Kd_joint qd + gravity
    Swing legs (world-frame reference from the SwingPlanner, no ground force):
        tau = J^T ( Kp_sw (p_des - p) + Kd_sw (v_des - v) )  - Kd_joint qd + gravity

    f_mpc is the MPC ground force (blended in from a static weight share by the ramp).
    p_nom is the neutral foot position in the leg frame, shifted in z by the height command
    so that the legs themselves move the body to the commanded height.
    """

    def __init__(self, model, data, mass_kg: float = 12.0, z_neutral_m: float = 0.20, com_offset_m=(0.0, 0.0, 0.0), com_model: CoMModel = None):
        self.driver = LegDriver(model, data)
        # true CoM minus the body-frame origin, in the body frame (m). Every foot vector handed to
        # the estimator / MPC / hold is taken relative to the CoM, so state.pos is the CoM.
        self.c_body_m = np.asarray(com_offset_m, dtype=float).reshape(3)
        self.mass_kg = mass_kg               # set to mpc.cfg.mass
        self.z_neutral_m = z_neutral_m       # body height at which Offset.neutral_foot_pos_lf is valid
        self.cmd = LegCommand(z_des_m=z_neutral_m)   # default command; Core shares this object (or passes its own to update)
        self.com_model = com_model

        self.kp_hold = 300.0                 # N/m   Cartesian stiffness toward the nominal foot position
        self.kd_hold = 5.0                   # N s/m

        self.kp_swing = 2000.0                # N/m   swing foot tracking (tune up if the foot lags)
        self.kd_swing = 10.0                  # N s/m

        self.kp_walk = 600.0                 # N/m   walking stance xy: foot anchored in the world, tracked vs the reference pose
        self.kp_walk_z = 800.0               # N/m   walking stance z: legs hold the reference height / attitude
        self.kd_walk_z = 100.0
        self.k_yaw = 0.75                     # 0 = no yaw spring, 1 = full yaw correction

        self.walk_err_max_m = 0.03           # per-axis clamp on the walking-stance position error
        self.kd_joint = 0.60                 # walk/stand value; tune until body no longer oscillating
        self._damp_scale = 1.0               # slewed copy
        self.damp_slew_per_s = 20.0          # avoid torque steps at mode switches
        self.tau_max_nm = MAX_TORQUE         # should match motor max torque
        self.gravity_comp = True             # data.qfrc_bias (sim only; model it on hardware)

        self._state = State()
        self.nom_offset_xy = np.zeros((4, 2))  # per-leg shift of the nominal foot (body frame, m); grows with each step

        self._foot_lf = [FK.solve_servo(i, self.driver.get_angles(i), BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM, ANKLE_LENGTH_MM) for i in range(4)]
        self.last_tau = np.zeros((4, 3))
        self.last_tau_raw = np.zeros((4, 3))

        self.f_floor_n = 2.0                 # min ground normal force on a stance foot [N], guard againt hovering feet (0 N) from MPC

        self.mu = 0.4
        self.clamp_friction = False

        self.v_des_dbg = 0.0

    # --------------------------- queries ---------------------------
    def stance_flags(self) -> List[bool]:
        return [bool(f) for f in self.cmd.stance]

    def foot_pos_body_m(self) -> List[Vec3]:
        return np.array([vec3_to_np(leg_to_body_frame(i, self._foot_lf[i]), scale=MM_TO_M) - self.c_body_m for i in range(4)])
    

    def nominal_foot_body_m(self, i: int) -> np.ndarray:
        """Level-body nominal foot position, CoM-relative, body axes [m], at the commanded height."""
        return vec3_to_np(
            leg_to_body_frame(i, Offset.neutral_foot_pos_lf[i]), scale=MM_TO_M) \
            - self.c_body_m + np.array([self.nom_offset_xy[i, 0], self.nom_offset_xy[i, 1], self.z_neutral_m - self.cmd.z_des_m])

    # --------------------------- update ---------------------------
    def update(self, dt_s: float, state: State = None, cmd: LegCommand = None) -> None:
        """Call EVERY control tick, after the estimator update."""
        if state is not None:
            self._state = state
        if cmd is not None:
            self.cmd = cmd

        s = self._state
        R_bw = rot_from_rpy(np.array([s.roll, s.pitch, s.yaw]))

        target = self.cmd.joint_damp_scale
        step = self.damp_slew_per_s * dt_s
        self._damp_scale += float(np.clip(target - self._damp_scale, -step, step))

        if self.com_model is not None:                       # before the leg loop, so p and _foot_lf agree
            self.c_body_m = self.com_model(self.driver.data.qpos[7:])

        for i in range(4):
            q = self.driver.get_angles(i)
            qd = self.driver.get_velocities(i)
            self._foot_lf[i] = FK.solve_servo(i, q, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM, ANKLE_LENGTH_MM)
            tau = self._leg_torque(i, q, qd, R_bw)
            self.last_tau[i] = tau
            self.driver.set_torques(i, tau)
            self.driver.hold_ankle_vertical(i)

    # --------------------------- torque ---------------------------
    def _leg_torque(self, i: int, q: Theta3, qd: np.ndarray, R_bw: np.ndarray) -> np.ndarray:
        J = FK.jacobian_servo(i, q, BODY_COXA_X_MM, FEMUR_LENGTH_MM, TIBIA_LENGTH_MM) * MM_TO_M
        p = vec3_to_np(leg_to_body_frame(i, self._foot_lf[i]), scale=MM_TO_M) - self.c_body_m
        v = J @ qd

        if self.cmd.foot_body_des is not None:          # jumping
            kp, kd = self.cmd.foot_body_gain
            F = kp * (self.cmd.foot_body_des[i] - p) - kd * v
        elif self.cmd.stance[i]:                        # stance
            F = self._stance_force(i, p, v, R_bw)
        else:                                           # swing
            F = self._swing_force(i, p, v, R_bw)
        tau = J.T @ F - self.kd_joint * self._damp_scale * qd
        if self.gravity_comp:
            tau = tau + self.driver.get_bias(i)
        self.last_tau_raw[i] = tau
        return np.clip(tau, -self.tau_max_nm, self.tau_max_nm)

    def _stance_force(self, i: int, p: np.ndarray, v: np.ndarray, R_bw: np.ndarray) -> np.ndarray:
        s, c = self._state, self.cmd
        ramp = c.force_ramp
        kp = np.array([self.kp_walk, self.kp_walk, self.kp_walk_z])
        kd = np.array([self.kd_hold, self.kd_hold, self.kd_walk_z])

        # feed-forward: leg pushes the ground with -f (static weight share fades into the MPC force)
        f_static = np.array([0.0, 0.0, self.mass_kg * G / max(1, int(c.stance.sum()))])
        F_ff = -(R_bw.T @ ((1.0 - ramp) * f_static + ramp * c.f_world[i]))

        if c.walk_ref is None:
            # hold: nominal foot for the commanded pose, spring fades out as the MPC force fades in
            p_des = rot_from_rpy(np.array([c.roll_des, c.pitch_des, 0.0])).T @ self.nominal_foot_body_m(i)
            v_des = np.zeros(3)
            kp = np.full(3, self.kp_hold * (1.0 - ramp) * c.hold_gain_scale[0])
            kd = self.kd_hold * c.hold_gain_scale[1]
            lim = np.inf
        else:
            # walk: pose impedance about the reference body pose; foot sweeps back at the reference velocity
            ref_xy, vref_xy, anchors = c.walk_ref
            yaw_err = np.arctan2(np.sin(c.yaw_des - s.yaw), np.cos(c.yaw_des - s.yaw))   # wrapped to +-pi
            R_ref = rot_from_rpy(np.array([c.roll_des, c.pitch_des, s.yaw + self.k_yaw * yaw_err]))
            p_des = R_ref.T @ (anchors[i] - np.array([*ref_xy, c.z_des_m]))
            w = s.angular_vel
            w_b = R_bw.T @ np.array([w[0], w[1], c.yaw_rate_des])   # world frame: desired yaw rate replaces measured
            v_des = R_bw.T @ np.array([-vref_xy[0], -vref_xy[1], 0.0]) - np.cross(w_b, p_des)
            self.v_des_dbg = v_des
            lim = self.walk_err_max_m

        e = np.clip(p_des - p, -lim, lim)
        F = F_ff + kp * e + kd * (v_des - v)

        # the ground can only push: ground normal = -F_w[2] must stay >= f_floor
        F_w = R_bw @ F
        F_w[2] = min(F_w[2], -self.f_floor_n)
        if self.clamp_friction and c.walk_ref is not None:
            ft, ft_max = np.linalg.norm(F_w[:2]), self.mu * -F_w[2]
            if ft > ft_max:
                F_w[:2] *= ft_max / ft
        return R_bw.T @ F_w

    def _swing_force(self, i: int, p: np.ndarray, v: np.ndarray, R_bw: np.ndarray) -> np.ndarray:
        """Cartesian PD in the body frame toward the world-frame swing reference.
        p_b = R^T (p_w - com);  dp_b/dt = R^T (v_w - v_com) - w_b x p_b."""
        s, c = self._state, self.cmd
        p_des = R_bw.T @ (c.swing_p_w[i] - s.pos)
        w_b = R_bw.T @ s.angular_vel
        v_des = R_bw.T @ (c.swing_v_w[i] - s.linear_vel) - np.cross(w_b, p_des)

        return self.kp_swing * (p_des - p) + self.kd_swing * (v_des - v)