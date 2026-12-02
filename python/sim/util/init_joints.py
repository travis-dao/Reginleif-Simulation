import mujoco

from .build_sim_xml import INITIAL_JOINT_ANGLES

def init_joints(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Set configured initial joint angles, stored in radians."""
    for joint_name, angle in INITIAL_JOINT_ANGLES.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            raise ValueError(f"Joint '{joint_name}' not found")

        qpos_adr = int(model.jnt_qposadr[jid])
        data.qpos[qpos_adr] = angle