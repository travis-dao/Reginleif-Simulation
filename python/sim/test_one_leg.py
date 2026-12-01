# mjpython python/sim/test_one_leg.py
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# Make python/ importable when running this file directly.
PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))

from movement.leg import Theta3, FK
import movement.leg.leg_config as leg_cfg
from sim.util import build_sim_xml, INITIAL_JOINT_ANGLES
import sim.config as cfg
from sim.one_leg_cartesian_pd import OneLegCartesianPD

LEG_ID = 0
START_HEIGHT = 0.5
PRINT_EVERY_STEPS = 1000


def vec3_array(v) -> np.ndarray:
    return np.array([v.x, v.y, v.z], dtype=float)


def set_initial_joint_angles(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Set configured initial joint angles, stored in radians."""
    for joint_name, angle in INITIAL_JOINT_ANGLES.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            raise ValueError(f"Joint '{joint_name}' not found")

        qpos_adr = int(model.jnt_qposadr[jid])
        data.qpos[qpos_adr] = angle


def main() -> None:
    # Build a separate XML for this experiment.
    dst = str(Path(__file__).resolve().parents[2] / "models" / "spider" / "reginleif_one_leg.xml")
    build_sim_xml(cfg.SRC, dst, start_height=START_HEIGHT)

    model = mujoco.MjModel.from_xml_path(dst)
    data = mujoco.MjData(model)

    # Disable gravity for this diagnostic.
    model.opt.gravity[:] = 0.0

    mujoco.mj_resetData(model, data)
    set_initial_joint_angles(model, data)
    mujoco.mj_forward(model, data)

    # ---------------------------------------------------------------
    # 1. Derive the neutral target directly from FK.
    # ---------------------------------------------------------------
    angle_names = (f"leg{LEG_ID}_coxa", f"leg{LEG_ID}_femur", f"leg{LEG_ID}_tibia",)
    servo_angles_deg = [np.rad2deg(INITIAL_JOINT_ANGLES[name]) for name in angle_names]
    angles = Theta3(
        coxa=float(servo_angles_deg[0]),
        femur=float(servo_angles_deg[1]),
        tibia=float(servo_angles_deg[2]),
    )

    fk_foot = FK.solve_servo(leg_id=LEG_ID, servo_angles=angles, coxa_offset=leg_cfg.BODY_COXA_X_MM, femur=leg_cfg.FEMUR_LENGTH_MM, tibia=leg_cfg.TIBIA_LENGTH_MM)

    # FK returns millimetres in the leg frame.
    neutral_leg_mm = vec3_array(fk_foot)
    neutral_leg_m = neutral_leg_mm * 1e-3

    print("\n--- FK-derived neutral target ---")
    print(f"Leg ID:              {LEG_ID}")
    print(f"Initial servo angles: {angles}")
    print(f"FK neutral (leg):     {neutral_leg_mm} mm")

    # ---------------------------------------------------------------
    # 2. Compare MuJoCo's initial foot position in the same frame.
    # ---------------------------------------------------------------
    controller = OneLegCartesianPD(model, data, leg_id=LEG_ID, base_body_name=cfg.BASE_BODY_NAME, leg_frame_body_name=f"leg{LEG_ID}_yaw_motor_link")

    mujoco_foot_leg_m = controller.endpoint_position()
    mujoco_foot_leg_mm = mujoco_foot_leg_m * 1000.0
    fk_mujoco_difference_mm = mujoco_foot_leg_mm - neutral_leg_mm

    print("\n--- FK vs MuJoCo initial foot position ---")
    print(f"FK foot (leg):        {neutral_leg_mm} mm")
    print(f"MuJoCo foot (leg):    {mujoco_foot_leg_mm} mm")
    print(f"MuJoCo - FK:          {fk_mujoco_difference_mm} mm")
    print(f"Difference magnitude: {np.linalg.norm(fk_mujoco_difference_mm):.2f} mm")

    # Use the FK result as the Cartesian target, not Offset.
    controller.set_target_leg(neutral_leg_m)

    print("\n--- Cartesian PD test ---")
    print(f"Neutral target (leg): {neutral_leg_m} m")
    print(f"Initial foot (leg):   {mujoco_foot_leg_m} m")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            result = controller.update()
            mujoco.mj_step(model, data)

            # Keep the robot's base fixed during this test.
            controller.restore_base_pose()
            mujoco.mj_forward(model, data)

            viewer.sync()


if __name__ == "__main__":
    main()
