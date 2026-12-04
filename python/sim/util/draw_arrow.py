import mujoco
import mujoco.viewer
import numpy as np


def draw_arrow(viewer: mujoco.viewer.Handle, model: mujoco.MjModel, data: mujoco.MjData, f_world: np.ndarray) -> None:
    """Draw XYZ force-component arrows at each foot."""
    scene = viewer.user_scn
    scene.ngeom = 0

    FORCE_SCALE = 0.05  # meters per Newton
    ARROW_RADIUS = 0.005

    colors = [
        [1.0, 0.0, 0.0, 1.0],  # X: red
        [0.0, 0.0, 1.0, 1.0],  # Y: blue
        [0.0, 1.0, 0.0, 1.0],  # Z: green
    ]

    for i in range(4):
        name = f"leg{i}_lower_leg_link_sphere"
        foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

        if foot_id == -1:
            continue

        origin = data.geom_xpos[foot_id].copy()

        for j in range(3):
            # Only the j-th component is nonzero.
            component = np.zeros(3)
            component[j] = f_world[i, j]

            # Signed component determines arrow direction.
            endpoint = origin + FORCE_SCALE * component

            # Skip near-zero components.
            if abs(f_world[i, j]) < 1e-6:
                continue

            geom = scene.geoms[scene.ngeom]

            mujoco.mjv_initGeom(geom, type=mujoco.mjtGeom.mjGEOM_ARROW, size=np.zeros(3), pos=np.zeros(3), mat=np.eye(3).flatten(), rgba=np.array(colors[j], dtype=np.float32))
            mujoco.mjv_connector(geom, type=mujoco.mjtGeom.mjGEOM_ARROW, width=ARROW_RADIUS, from_=origin, to=endpoint)

            scene.ngeom += 1