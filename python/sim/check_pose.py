import mujoco
import mujoco.viewer

import sys
from pathlib import Path

# Add the python/ directory to the module search path.
PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))

from sim.util import build_sim_xml, make_hold_base
import sim.config as cfg


def main():
    build_sim_xml(cfg.SRC, cfg.DST)

    model = mujoco.MjModel.from_xml_path(str(cfg.DST))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    hold_base = make_hold_base(model, data)

    # Print initial joint angles in degrees.
    print("\nInitial Joint Angles:")
    for jnt_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)

        # Skip the free joint.
        if model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue

        qpos_addr = model.jnt_qposadr[jnt_id]
        angle_rad = data.qpos[qpos_addr]
        angle_deg = angle_rad * 180.0 / 3.141592653589793

        print(f"{name:15s}: {angle_deg:7.2f}°")

    # Print world-frame positions of the foot link spheres.
    # print("\nFoot Sphere Positions (world frame, meters):")
    # for leg in range(4):
    #     geom_name = f"{['leg0', 'leg1', 'leg2', 'leg3'][leg]}_lower_leg_link_sphere"
    #     geom_id = mujoco.mj_name2id(
    #         model, mujoco.mjtObj.mjOBJ_GEOM, geom_name
    #     )

    #     if geom_id == -1:
    #         print(f"{geom_name}: NOT FOUND")
    #         continue

    #     x, y, z = data.geom_xpos[geom_id]
    #     print(f"{geom_name:30s}: x={x: .4f}, y={y: .4f}, z={z: .4f}")

    print()

    # Launch the interactive viewer.
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            hold_base()
            mujoco.mj_step(model, data)
            viewer.sync()


if __name__ == "__main__":
    main()