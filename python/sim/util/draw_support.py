
from typing import List

import mujoco
import mujoco.viewer
import numpy as np

FL, FR, BR, BL = range(4)


def draw_support(
    viewer: mujoco.viewer.Handle,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    stance: np.ndarray,
) -> None:
    """Draw the support line/polygon and projected base_link position."""
    grounded_feet_idx = np.flatnonzero(stance)

    if len(grounded_feet_idx) < 2:
        return

    scene = viewer.user_scn

    POLYGON_COLOR = [
        228.0 / 360.0,
        129.0 / 360.0,
        240.0 / 360.0,
        0.79,
    ]
    COM_INSIDE_COLOR = [0.0, 1.0, 0.0, 1.0]
    COM_OUTSIDE_COLOR = [1.0, 0.0, 0.0, 1.0]

    LINE_RADIUS = 0.005
    COM_RADIUS = 0.025
    GROUND_Z = 0.0

    # Collect grounded foot positions, projected onto z = 0.
    foot_positions = []

    for i in grounded_feet_idx:
        name = f"leg{i}_foot_link_geom"
        geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, name
        )

        if geom_id == -1:
            continue

        pos = data.geom_xpos[geom_id].copy()
        pos[2] = GROUND_Z
        foot_positions.append(pos)

    if len(foot_positions) < 2:
        return

    foot_positions = np.asarray(foot_positions)

    # Get base_link position and project it onto the ground.
    body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "base_link"
    )
    if body_id == -1:
        return

    com_ground = data.xpos[body_id].copy()
    com_ground[2] = GROUND_Z

    # Draw a line when exactly two feet are grounded.
    if len(foot_positions) == 2:
        start, end = foot_positions

        geom = scene.geoms[scene.ngeom]

        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.array([LINE_RADIUS, 0.0, 0.0]),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=np.array(POLYGON_COLOR, dtype=np.float32),
        )

        mujoco.mjv_connector(
            geom,
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            width=LINE_RADIUS,
            from_=start,
            to=end,
        )

        scene.ngeom += 1

        # Check whether the projected CoM lies on the support line.
        line_vec = end[:2] - start[:2]
        line_len_sq = np.dot(line_vec, line_vec)

        if line_len_sq > 1e-12:
            t = np.clip(
                np.dot(com_ground[:2] - start[:2], line_vec)
                / line_len_sq,
                0.0,
                1.0,
            )
            closest = start[:2] + t * line_vec
            distance = np.linalg.norm(com_ground[:2] - closest)
            inside = distance < 0.02
        else:
            inside = (
                np.linalg.norm(com_ground[:2] - start[:2]) < 0.02
            )

    else:
        # Sort vertices around their centroid to avoid crossing edges.
        center_xy = foot_positions[:, :2].mean(axis=0)
        angles = np.arctan2(
            foot_positions[:, 1] - center_xy[1],
            foot_positions[:, 0] - center_xy[0],
        )
        foot_positions = foot_positions[np.argsort(angles)]

        # Test whether the projected base position is inside the polygon.
        x, y = com_ground[:2]
        inside = False
        n = len(foot_positions)

        for i in range(n):
            x1, y1 = foot_positions[i - 1, :2]
            x2, y2 = foot_positions[i, :2]

            if (y1 > y) != (y2 > y):
                x_intersect = x1 + (
                    (y - y1) * (x2 - x1) / (y2 - y1)
                )
                if x < x_intersect:
                    inside = not inside

        # Draw support polygon edges.
        for i in range(n):
            start = foot_positions[i]
            end = foot_positions[(i + 1) % n]

            geom = scene.geoms[scene.ngeom]

            mujoco.mjv_initGeom(
                geom,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=np.array([LINE_RADIUS, 0.0, 0.0]),
                pos=np.zeros(3),
                mat=np.eye(3).flatten(),
                rgba=np.array(POLYGON_COLOR, dtype=np.float32),
            )

            mujoco.mjv_connector(
                geom,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                width=LINE_RADIUS,
                from_=start,
                to=end,
            )

            scene.ngeom += 1

        # Draw the center of the support quadrilateral when all
        # four legs are grounded.
        if len(grounded_feet_idx) == 4 and len(foot_positions) == 4:
            support_center = foot_positions.mean(axis=0)

            SUPPORT_CENTER_RADIUS = 0.015
            SUPPORT_CENTER_COLOR = [0.0, 0.5, 1.0, 1.0]

            geom = scene.geoms[scene.ngeom]

            mujoco.mjv_initGeom(
                geom,
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=np.array([SUPPORT_CENTER_RADIUS, 0.002, 0.0]),
                pos=support_center,
                mat=np.eye(3).flatten(),
                rgba=np.array(SUPPORT_CENTER_COLOR, dtype=np.float32),
            )

            scene.ngeom += 1

    # Draw base_link as a flat circle:
    # green if inside/near the support region, red otherwise.
    geom = scene.geoms[scene.ngeom]
    com_color = COM_INSIDE_COLOR if inside else COM_OUTSIDE_COLOR

    mujoco.mjv_initGeom(
        geom,
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=np.array([COM_RADIUS, 0.002, 0.0]),
        pos=com_ground,
        mat=np.eye(3).flatten(),
        rgba=np.array(com_color, dtype=np.float32),
    )

    scene.ngeom += 1
