
import mujoco
import numpy as np


def make_hold_base(model, data, body_name="base_link"):
    """Create a function that holds a free base at its captured pose."""

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id == -1:
        raise ValueError(f"Body '{body_name}' not found")

    # Find the body's free joint.
    joint_id = model.body_jntadr[body_id]
    if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Body '{body_name}' has no free joint")

    qpos_addr = model.jnt_qposadr[joint_id]
    dof_addr = model.jnt_dofadr[joint_id]

    # Capture the base's current position and orientation.
    hold_qpos = data.qpos[qpos_addr:qpos_addr + 7].copy()

    def hold_base():
        """Restore the captured base pose and zero its velocity."""
        data.qpos[qpos_addr:qpos_addr + 7] = hold_qpos
        data.qvel[dof_addr:dof_addr + 6] = 0.0

    return hold_base
