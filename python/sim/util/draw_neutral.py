import mujoco
import mujoco.viewer
import numpy as np

from movement import Offset

FL, FR, BR, BL = range(4)


def draw_neutral(viewer: mujoco.viewer.Handle, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Draw each leg's neutral foot position on the ground, following body yaw."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if body_id == -1:
        return

    scene = viewer.user_scn

    FRONT_COLOR = [1.0, 0.85, 0.0, 1.0]  # yellow: FL, FR
    REAR_COLOR = [1.0, 1.0, 1.0, 0.8]    # white: BR, BL

    NEUTRAL_RADIUS = 0.015
    GROUND_Z = 0.0
    MM_TO_M = 1e-3

    # Heading only: roll and pitch must not shift the ground points.
    R = data.xmat[body_id].reshape(3, 3)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    R_yaw = np.array([[c, -s], [s, c]])

    base_xy = data.xpos[body_id][:2]

    for i in (FL, FR, BR, BL):
        if scene.ngeom >= scene.maxgeom:
            return

        # Body frame (mm) -> world frame (m).
        neutral = Offset.neutral_foot_pos_bf[i]
        offset_xy = np.array([neutral.x, neutral.y]) * MM_TO_M
        pos = np.array([*(base_xy + R_yaw @ offset_xy), GROUND_Z])

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=np.array([NEUTRAL_RADIUS, 0.002, 0.0]),
            pos=pos,
            mat=np.eye(3).flatten(),
            rgba=np.array(FRONT_COLOR if i in (FL, FR) else REAR_COLOR, dtype=np.float32)
        )

        scene.ngeom += 1