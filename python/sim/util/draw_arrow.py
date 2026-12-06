import mujoco
import mujoco.viewer
import numpy as np


def draw_arrow(viewer: mujoco.viewer.Handle, model: mujoco.MjModel, data: mujoco.MjData, core) -> None:
    """Draw XYZ force-component arrows at each foot."""
    scene = viewer.user_scn
    scene.ngeom = 0

    FORCE_SCALE = 0.02  # meters per Newton
    ARROW_RADIUS = 0.005

    colors = [
        [1.0, 0.0, 0.0, 1.0],  # X: red
        [0.0, 0.0, 1.0, 1.0],  # Y: blue
        [0.0, 1.0, 0.0, 1.0],  # Z: green
    ]

    # Sum the force components across all four feet.
    net_force = core._f_world.sum(axis=0)
    net_force[2] -= round(core.mpc.cfg.mass * 9.81, 1)
    # print("Net force [Fx, Fy, Fz]:", net_force)

    # Draw net-force component arrows at the body origin.
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    if body_id != -1:
        body_origin = data.xpos[body_id].copy()
        body_origin[2] += 0.1

        for j in range(3):
            if abs(net_force[j]) < 1e-6:
                continue

            component = np.zeros(3)
            component[j] = net_force[j]
            endpoint = body_origin + FORCE_SCALE * component

            geom = scene.geoms[scene.ngeom]

            mujoco.mjv_initGeom(geom, type=mujoco.mjtGeom.mjGEOM_ARROW, size=np.zeros(3), pos=np.zeros(3), mat=np.eye(3).flatten(), rgba=np.array(colors[j], dtype=np.float32))
            mujoco.mjv_connector(geom, type=mujoco.mjtGeom.mjGEOM_ARROW, width=ARROW_RADIUS * 2, from_=body_origin, to=endpoint)

            scene.ngeom += 1

    for i in range(4):
        name = f"leg{i}_lower_leg_link_sphere"
        foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

        if foot_id == -1:
            continue

        origin = data.geom_xpos[foot_id].copy()

        for j in range(3):
            # Only the j-th component is nonzero.
            component = np.zeros(3)
            component[j] = core._f_world[i, j]

            # Signed component determines arrow direction.
            endpoint = origin + FORCE_SCALE * component

            # Skip near-zero components.
            if abs(core._f_world[i, j]) < 1e-6:
                continue

            geom = scene.geoms[scene.ngeom]

            mujoco.mjv_initGeom(geom, type=mujoco.mjtGeom.mjGEOM_ARROW, size=np.zeros(3), pos=np.zeros(3), mat=np.eye(3).flatten(), rgba=np.array(colors[j], dtype=np.float32))
            mujoco.mjv_connector(geom, type=mujoco.mjtGeom.mjGEOM_ARROW, width=ARROW_RADIUS, from_=origin, to=endpoint)

            scene.ngeom += 1