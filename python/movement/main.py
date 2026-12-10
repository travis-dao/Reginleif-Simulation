# mjpython python/sim/main.py

import time
import numpy as np
import mujoco
import mujoco.viewer

import sys
from pathlib import Path

# Add the python/ directory to the module search path.
PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))

from movement import *
from sim import util, config
from sim.util import Logger
from input import StateVisualizer, InputController

LOG_PATH = PYTHON_DIR / "sim" / "log" / "main.npz"

SPHERE_R = 0.0163085
START_HEIGHT = -Offset.neutral_foot_pos_lf[0].z * 1e-3 + SPHERE_R + 0.002   # hip height + foot radius + 2 mm

# walk test: after the MPC is fully ramped in, wait WALK_DELAY_S, walk at WALK_VEL (heading frame,
# x forward, y left) for WALK_TIME_S, then command zero (the gait stops and Core returns to STAND)
WALK_VEL = (0.07, 0.0)
WALK_DELAY_S = 1.0
WALK_TIME_S = 6.0

PUSH_S = 0.25          # STAND -> WALK: CoM push duration, also the scheduler's gait start delay
VEL_LIMIT = 0.3       # clamp on the commanded speed (also the StancePlanner's v_max)


def build():
    util.build_sim_xml(src=config.SRC, dst=config.DST, start_height=START_HEIGHT)

    model = mujoco.MjModel.from_xml_path(config.DST)

    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)
    util.init_joints(model, data)
    mujoco.mj_forward(model, data)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    mass = float(model.body_subtreemass[body_id])

    mpc = MPC(MPCConfig(
        mass=mass, I_body=util.subtree_inertia(model, data, body_id), mu=0.4,
        f_min=0.0, f_max=float(G * mass / 4 * 2.25),
        # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
        # (overwritten by Q_HOLD in Core.__init__)
        Q_diag=np.array([20, 30, 50,
                         1, 1, 50,
                         40, 1, 1,
                         50, 20, 5,
                         0]),
    ))
    # CoM offset in the body frame at the neutral pose (subtree CoM: matches the mass and inertia above)
    R_b = data.xmat[body_id].reshape(3, 3)
    c_body = R_b.T @ (data.subtree_com[body_id] - data.xpos[body_id])
    print("CoM offset in body frame [m]:", np.round(c_body, 4))
    lc = LegController(model, data, mass_kg=mass, com_offset_m=c_body)
    imu = Imu(model, data, "base_link")
    contact_detector = FootContactDetector(model)

    # z_des / z_neutral are latched from the measured standing height once the robot has settled.
    # Until then z_ref == z_neutral == 0, so the leg controller applies no height offset.
    core = Core(CoreConfig(mpc, lc, solve_period_s=0.02,
                push_s=PUSH_S, vel_limit_mps=VEL_LIMIT, contact_detector=contact_detector))

    # start the estimator at the known spawn pose
    # (state.pos is the CoM, so initialise it at the CoM, not the body origin)
    core.reset(data.subtree_com[body_id].copy(), np.zeros(3), imu.read())

    return model, data, body_id, core, lc, imu


def sim():
    model, data, body_id, core, lc, imu = build()

    state_visualizer = StateVisualizer()
    input_controller = InputController()
    logger = Logger()

    mpc_active = False
    z0 = 0.0
    t_ready = None
    t_walk = None          # time the walk command was issued
    walk_stopped = False
    prev_mode = core.mode
    fault_reported = False

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                step_start = time.time()
                dt = model.opt.timestep

                input = input_controller.get_input()

                imu.update(dt)
                s = core.estimate(dt, imu.read())

                state_visualizer.update(
                    mode=core.mode,
                    state=core.state,
                    z_des=core.body_cmd.z_ref,
                    f_world=core.mpc_runner._f_world,
                )

                # Engage MPC once the robot has settled.
                if not mpc_active:
                    if data.time > config.SETTLE_TIME_S and np.linalg.norm(s.linear_vel) < config.SETTLE_VEL:
                        z0 = core.latch_height()
                        core.set_attitude(0.0, 0.1)
                        core.engage()                      # latches yaw/hold point and restarts the force ramp
                        mpc_active = True

                        print(f"MPC engaged at t={data.time:.2f}s, z0={z0:.3f} m")
                        print(f"Base height: {data.xpos[body_id][2]:.3f} m")

                if mpc_active:
                    # walk test: starts once the MPC is fully ramped in (Core also waits for this)
                    if lc.cmd.force_ramp >= 1.0:
                        if t_ready is None:
                            t_ready = data.time
                        if t_walk is None and data.time - t_ready > WALK_DELAY_S:
                            core.set_velocity(WALK_VEL, 0.1)      # STAND -> PUSH -> WALK
                            t_walk = data.time
                            print(f"t={data.time:.2f} walk command {WALK_VEL}")
                        elif t_walk is not None and not walk_stopped and data.time - t_walk > WALK_TIME_S:
                            core.set_velocity((0.0, 0.0))    # gait stops, then WALK -> STAND
                            walk_stopped = True
                            print(f"t={data.time:.2f} stop command")

                    core.sense(data)                         # measured foot contact -> touchdown gate
                    core.update(dt)

                    if core.mode != prev_mode:
                        print(f"t={data.time:.2f} mode {prev_mode.name} -> {core.mode.name}")
                        prev_mode = core.mode
                    if core.touchdown.fault and not fault_reported:
                        print(f"t={data.time:.2f} FAULT: a foot never found the ground")
                        fault_reported = True

                    logger(core, data.time)

                lc.update(dt, core.estimator.state)

                mujoco.mj_step(model, data)

                viewer.user_scn.ngeom = 0
                util.draw_arrow(viewer, model, data, core.mpc_runner._f_world, core.mpc.cfg.mass)
                util.draw_support(viewer, model, data, np.array(core.gait.scheduler.stance))

                viewer.sync()

                sleep = dt - (time.time() - step_start)
                if sleep > 0:
                    time.sleep(sleep if core.mode.name != "WALK" else sleep * 1)
    finally:
        state_visualizer.close()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.save(str(LOG_PATH))


if __name__ == "__main__":
    sim()