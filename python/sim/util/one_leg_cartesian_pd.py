
from __future__ import annotations

import mujoco
import numpy as np


class OneLegCartesianPD:
    """Cartesian PD controller with position and force in the leg frame."""

    JOINT_NAMES = ("coxa", "femur", "tibia")

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        leg_id: int = 0,
        base_body_name: str = "base_link",
        leg_frame_body_name: str | None = None,
        kp: float = 300.0,
        kd: float = 8.0,
        joint_kp: float = 30.0,
        joint_kd: float = 2.0,
        max_torque: float = 6.0,
        max_force: float = 40.0,
    ):
        self.model = model
        self.data = data
        self.leg_id = leg_id
        self.kp = kp
        self.kd = kd
        self.joint_kp = joint_kp
        self.joint_kd = joint_kd
        self.max_torque = max_torque
        self.max_force = max_force

        # The frame used by FK.solve_servo().
        if leg_frame_body_name is None:
            leg_frame_body_name = f"leg{leg_id}_yaw_motor_link"

        self.leg_frame_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, leg_frame_body_name)
        if self.leg_frame_body_id < 0:
            raise ValueError(f"Leg frame body '{leg_frame_body_name}' not found")

        # Foot site is colocated with the foot sphere.
        site_name = f"leg{leg_id}_foot"
        self.foot_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.foot_site_id < 0:
            raise ValueError(f"MuJoCo site '{site_name}' not found")

        # Find the three controlled joints, actuators, qpos and DoFs.
        joint_ids = []
        actuator_ids = []
        qpos_ids = []
        dof_ids = []

        for joint_name in self.JOINT_NAMES:
            name = f"leg{leg_id}_{joint_name}"

            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_act")

            if jid < 0:
                raise ValueError(f"MuJoCo joint '{name}' not found")
            if aid < 0:
                raise ValueError(f"MuJoCo actuator '{name}_act' not found")

            joint_ids.append(jid)
            actuator_ids.append(aid)
            qpos_ids.append(int(model.jnt_qposadr[jid]))
            dof_ids.append(int(model.jnt_dofadr[jid]))

        self.joint_ids = np.asarray(joint_ids, dtype=int)
        self.actuator_ids = np.asarray(actuator_ids, dtype=int)
        self.qpos_ids = np.asarray(qpos_ids, dtype=int)
        self.dof_ids = np.asarray(dof_ids, dtype=int)

        # Hold every other actuated hinge joint at its initial angle.
        hold_actuators = []
        hold_qpos_ids = []
        hold_dof_ids = []
        hold_targets = []

        for aid in range(model.nu):
            jid = int(model.actuator_trnid[aid, 0])

            if jid < 0:
                continue
            if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            if jid in self.joint_ids:
                continue

            qpos_id = int(model.jnt_qposadr[jid])
            dof_id = int(model.jnt_dofadr[jid])

            hold_actuators.append(aid)
            hold_qpos_ids.append(qpos_id)
            hold_dof_ids.append(dof_id)
            hold_targets.append(float(data.qpos[qpos_id]))

        self.hold_actuators = np.asarray(hold_actuators, dtype=int)
        self.hold_qpos_ids = np.asarray(hold_qpos_ids, dtype=int)
        self.hold_dof_ids = np.asarray(hold_dof_ids, dtype=int)
        self.hold_targets = np.asarray(hold_targets, dtype=float)

        # Save the free root pose so the base can be restored after each step.
        self.base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
        if self.base_body_id < 0:
            raise ValueError(f"Base body '{base_body_name}' not found")

        root_joint_id = -1
        for jid in range(model.njnt):
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE and model.jnt_bodyid[jid] == self.base_body_id:
                root_joint_id = jid
                break

        if root_joint_id < 0:
            raise ValueError(f"No free joint attached directly to '{base_body_name}'")

        self.base_qpos_adr = int(model.jnt_qposadr[root_joint_id])
        self.base_dof_adr = int(model.jnt_dofadr[root_joint_id])
        self.base_qpos_initial = data.qpos[self.base_qpos_adr : self.base_qpos_adr + 7].copy()

        self.target_leg = self.endpoint_position()

    def _leg_rotation_world(self) -> np.ndarray:
        """Rotation matrix mapping leg-frame vectors into world coordinates."""
        return self.data.xmat[self.leg_frame_body_id].reshape(3, 3).copy()

    def set_target_leg(self, target_leg: np.ndarray) -> None:
        """Set the foot target in the leg frame, in metres."""
        self.target_leg = np.asarray(target_leg, dtype=float).reshape(3)

    def endpoint_position(self) -> np.ndarray:
        """Foot site position relative to the leg-frame origin, in metres."""
        R_world_leg = self._leg_rotation_world()
        p_foot_world = self.data.site_xpos[self.foot_site_id]
        p_leg_origin_world = self.data.xpos[self.leg_frame_body_id]

        return R_world_leg.T @ (p_foot_world - p_leg_origin_world)

    def endpoint_jacobian(self) -> np.ndarray:
        """Translational Jacobian in leg coordinates for the three leg joints."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.foot_site_id)

        # This test keeps the base and leg-frame origin fixed in world.
        # Therefore, rotate the site's world translational Jacobian into
        # the leg frame.
        R_world_leg = self._leg_rotation_world()
        jac_leg = R_world_leg.T @ jacp[:, self.dof_ids]

        return jac_leg

    def endpoint_velocity(self) -> np.ndarray:
        """Foot velocity in leg coordinates, in m/s."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.foot_site_id)

        velocity_world = jacp @ self.data.qvel
        return self._leg_rotation_world().T @ velocity_world

    def update(self) -> dict:
        """Calculate and apply torques. Call before each mj_step()."""
        mujoco.mj_forward(self.model, self.data)

        position_leg = self.endpoint_position()
        velocity_leg = self.endpoint_velocity()
        error_leg = self.target_leg - position_leg

        # Cartesian PD force in leg coordinates, in newtons.
        force_leg = self.kp * error_leg - self.kd * velocity_leg

        force_norm = np.linalg.norm(force_leg)
        if force_norm > self.max_force:
            force_leg *= self.max_force / force_norm

        # The Jacobian and force use the same frame:
        # torque = J_leg.T @ force_leg.
        tau = self.endpoint_jacobian().T @ force_leg
        tau = np.clip(tau, -self.max_torque, self.max_torque)
        self.data.ctrl[self.actuator_ids] = tau

        # Hold the other actuated hinge joints at their initial positions.
        if len(self.hold_actuators):
            q = self.data.qpos[self.hold_qpos_ids]
            qd = self.data.qvel[self.hold_dof_ids]

            hold_tau = self.joint_kp * (self.hold_targets - q) - self.joint_kd * qd
            hold_tau = np.clip(hold_tau, -self.max_torque, self.max_torque)
            self.data.ctrl[self.hold_actuators] = hold_tau

        return {
            "position": position_leg,
            "target": self.target_leg.copy(),
            "error": error_leg,
            "force": force_leg,
            "torque": tau,
        }

    def restore_base_pose(self) -> None:
        """Restore the root free joint to its initial pose."""
        start = self.base_qpos_adr
        self.data.qpos[start : start + 7] = self.base_qpos_initial
        self.data.qvel[self.base_dof_adr : self.base_dof_adr + 6] = 0.0