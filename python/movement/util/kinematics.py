import math
from typing import Optional

import mujoco
import numpy as np
from .leg_config import Vec3, Theta3
from .const import EPSILON

RAD_TO_DEG = 180.0 / math.pi
DEG_TO_RAD = math.pi / 180.0

def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# --------------------------------------------------------------------------
# kinematics (pure math, no simulator)
# IK is no longer in the control loop; it is kept for standing keyframes, reachability checks
# and FK/IK round-trip tests.
# --------------------------------------------------------------------------
class IK:
    @staticmethod
    def solve(target: Vec3, body_coxa_x_mm: float, femur_length_mm: float, tibia_length_mm: float) -> Optional[Theta3]:
        x, y, z = target.x, target.y, target.z
        c_min, c_max = abs(femur_length_mm - tibia_length_mm), (femur_length_mm + tibia_length_mm)

        r = math.hypot(x, y) - body_coxa_x_mm
        femur_to_tip = math.hypot(z, r)

        if (femur_to_tip > c_max + EPSILON or femur_to_tip < c_min - EPSILON or femur_to_tip < EPSILON):
            return None

        a, b, c = femur_length_mm, tibia_length_mm, femur_to_tip
        cos2 = clamp((a * a + c * c - b * b) / (2 * a * c), -1.0, 1.0)
        cos3 = clamp((a * a + b * b - c * c) / (2 * a * b), -1.0, 1.0)

        return Theta3(
            coxa=math.atan2(y, x) * RAD_TO_DEG,
            femur=(math.atan2(r, -z) + math.acos(cos2)) * RAD_TO_DEG,
            tibia=math.acos(cos3) * RAD_TO_DEG,
        )

    @staticmethod
    def invert_angles(a: Theta3) -> Theta3:
        """Flip for reverse-mounted servos."""
        return Theta3(180.0 - a.coxa, 180.0 - a.femur, 180.0 - a.tibia)


class FK:
    @staticmethod
    def solve(angles: Theta3, coxa_offset: float, femur: float, tibia: float, ankle: float = 0.0) -> Vec3:
        """Inverse of IK.solve: IK-convention angles (deg) -> foot position (mm), leg frame."""
        coxa = angles.coxa * DEG_TO_RAD
        phi_f = angles.femur * DEG_TO_RAD
        phi_t = phi_f + angles.tibia * DEG_TO_RAD - math.pi

        r = femur * math.sin(phi_f) + tibia * math.sin(phi_t)
        z = -(femur * math.cos(phi_f) + tibia * math.cos(phi_t)) - ankle

        rho = r + coxa_offset
        return Vec3(rho * math.cos(coxa), rho * math.sin(coxa), z)

    @staticmethod
    def solve_servo(leg_id: int, servo_angles: Theta3, coxa_offset: float, femur: float, tibia: float, ankle: float = 0.0) -> Vec3:
        """Measured joint angles (deg, servo convention) -> leg-frame foot position (mm),
        undoing the left-side invert and the right-side y flip."""
        right = leg_id == 1 or leg_id == 2
        a = servo_angles if right else IK.invert_angles(servo_angles)
        p = FK.solve(a, coxa_offset, femur, tibia, ankle)
        if right:
            p.y *= -1.0
        return p

    @staticmethod
    def jacobian_servo(leg_id: int, servo_angles: Theta3, coxa_offset: float,
                       femur: float, tibia: float) -> np.ndarray:
        """d(leg-frame foot position [mm]) / d(servo angles [rad]). 3x3, same conventions as
        solve_servo (left: q_ik = pi - q_servo, right: y flipped). Multiply by 1e-3 for m/rad."""
        right = leg_id == 1 or leg_id == 2
        a = servo_angles if right else IK.invert_angles(servo_angles)
        th = a.coxa * DEG_TO_RAD
        pf = a.femur * DEG_TO_RAD
        pt = pf + a.tibia * DEG_TO_RAD - math.pi

        r = femur * math.sin(pf) + tibia * math.sin(pt)
        rho = r + coxa_offset
        dr_f = femur * math.cos(pf) + tibia * math.cos(pt)
        dr_t = tibia * math.cos(pt)
        dz_f = femur * math.sin(pf) + tibia * math.sin(pt)
        dz_t = tibia * math.sin(pt)
        c, s = math.cos(th), math.sin(th)

        J = np.array([[-rho * s, c * dr_f, c * dr_t],
                      [ rho * c, s * dr_f, s * dr_t],
                      [ 0.0,     dz_f,     dz_t    ]])
        if right:
            J[1, :] *= -1.0          # y flip
        else:
            J = -J                   # q_ik = pi - q_servo for all three joints
        return J


# --------------------------------------------------------------------------
# MuJoCo interface (torque motors)
# --------------------------------------------------------------------------
class LegDriver:
    LEG_NAMES = ("leg0", "leg1", "leg2", "leg3")
    JOINTS = ("coxa", "femur", "tibia")

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        act, qpos, dof = [], [], []
        for leg in self.LEG_NAMES:
            a_ids, q_ids, d_ids = [], [], []
            for j in self.JOINTS:
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{leg}_{j}_act")
                if aid == -1:
                    raise KeyError(f"Actuator '{leg}_{j}_act' not found in model")
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{j}")
                if jid == -1:
                    raise KeyError(f"Joint '{leg}_{j}' not found in model")
                a_ids.append(aid)
                q_ids.append(model.jnt_qposadr[jid])
                d_ids.append(model.jnt_dofadr[jid])
            act.append(np.array(a_ids))
            qpos.append(np.array(q_ids))
            dof.append(np.array(d_ids))
        self._act_idx, self._q_idx, self._dof_idx = act, qpos, dof

        # independent ankle module
        self._ankle_act, self._ankle_q, self._ankle_dof = [], [], []
        for leg in self.LEG_NAMES:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{leg}_ankle_act")
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_ankle")
            if aid == -1 or jid == -1:
                raise KeyError(f"Ankle actuator/joint for '{leg}' not found in model")
            self._ankle_act.append(aid)
            self._ankle_q.append(model.jnt_qposadr[jid])
            self._ankle_dof.append(model.jnt_dofadr[jid])
        self.kp_ankle = 10.0        # Nm/rad, tune
        self.kd_ankle = 0.5       # Nm s/rad
        self.tau_max_ankle = 17.0   # Nm, tune

    def set_torques(self, leg_idx: int, tau_nm) -> None:
        """Joint torques (Nm), servo-joint convention (same sign as the angles get_angles reports)."""
        self.data.ctrl[self._act_idx[leg_idx]] = np.asarray(tau_nm, dtype=float)

    def get_angles(self, leg_idx: int) -> Theta3:
        """Measured joint angles (deg), servo convention."""
        q = self.data.qpos[self._q_idx[leg_idx]]
        return Theta3(coxa=float(q[0]) * RAD_TO_DEG,
                      femur=float(q[1]) * RAD_TO_DEG,
                      tibia=float(q[2]) * RAD_TO_DEG)

    def get_velocities(self, leg_idx: int) -> np.ndarray:
        """Measured joint velocities (rad/s)."""
        return self.data.qvel[self._dof_idx[leg_idx]].copy()

    def get_bias(self, leg_idx: int) -> np.ndarray:
        """Gravity + Coriolis torques of this leg's joints (sim only; on hardware use a model)."""
        return self.data.qfrc_bias[self._dof_idx[leg_idx]].copy()

    # -------------------------- ANKLE -------------------------- 
    def get_ankle_angle(self, leg_idx: int) -> float:
        """Measured ankle angle (deg), servo convention."""
        return float(self.data.qpos[self._ankle_q[leg_idx]]) * RAD_TO_DEG

    def get_ankle_velocity(self, leg_idx: int) -> float:
        return float(self.data.qvel[self._ankle_dof[leg_idx]])

    def ankle_target_deg(self, leg_idx: int) -> float:
        """Servo-convention ankle angle that keeps the foot link vertical in the body frame."""
        a = self.get_angles(leg_idx)
        right = leg_idx == 1 or leg_idx == 2
        return (360.0 if right else 180.0) - a.femur - a.tibia

    def hold_ankle_vertical(self, leg_idx: int) -> None:
        q = self.get_ankle_angle(leg_idx) * DEG_TO_RAD
        qd = self.get_ankle_velocity(leg_idx)
        q_des = self.ankle_target_deg(leg_idx) * DEG_TO_RAD
        qd_fd, qd_td = self.get_velocities(leg_idx)[1:3]
        qd_des = -(qd_fd + qd_td)                      # target's own rate, same on both sides
        tau = self.kp_ankle * (q_des - q) + self.kd_ankle * (qd_des - qd)
        tau += self.data.qfrc_bias[self._ankle_dof[leg_idx]]   # gravity comp, sim only
        self.data.ctrl[self._ankle_act[leg_idx]] = np.clip(tau, -self.tau_max_ankle, self.tau_max_ankle)