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
import util, config
from util import Logger
from input import InputController, InputVisualizer, StateVisualizer

LOG_PATH = PYTHON_DIR / "sim" / "log" / "main.npz"
MAX_SPEED_MM_S = 80          # full-stick forward speed passed to map_input_to_command

# The MPC plans against gravity and the engage logic waits for the robot to settle, so with a
# free base gravity must be ON. Only turn this on for kinematics-only diagnostics.

SPHERE_R = 0.0163085
START_HEIGHT = -Offset.neutral_foot_pos_lf[0].z * 1e-3 + SPHERE_R + 0.002   # hip height + foot radius + 2 mm

def contact_report(model, data):
    foot_gids = {}
    for i in range(4):
        for name in (f"leg{i}_foot", f"leg{i}_lower_leg_link_sphere"):
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if g != -1:
                foot_gids[g] = i
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    feet = {i: np.zeros(3) for i in range(4)}      # summed world force ON the foot from the floor
    others = {}                                    # non-foot geoms touching the floor
    f6 = np.zeros(6)
    for c in range(data.ncon):
        con = data.contact[c]
        if floor not in (con.geom1, con.geom2):
            continue
        other = con.geom2 if con.geom1 == floor else con.geom1
        mujoco.mj_contactForce(model, data, c, f6)
        f_world = con.frame.reshape(3, 3).T @ f6[:3]     # contact frame -> world
        if other in foot_gids:
            feet[foot_gids[other]] += f_world if con.geom1 == floor else -f_world
        else:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other)
            others[name] = others.get(name, 0.0) + abs(f6[0])
    return feet, others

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
        # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
        Q_diag=np.array([10, 10, 20,
                         0, 0, 50,
                         1, 1, 1,
                         50, 5, 5,
                         0]),
    ))
    lc = LegController(model, data, mass_kg=mass)
    imu = Imu(model, data, "base_link")

    # z_des is latched from the measured standing height once the robot has settled
    core = Core(mpc, lc, z_des_m=0.0, solve_period_s=0.02)

    # start the estimator at the known spawn pose (the estimate lives in this world frame from here on)
    qadr = model.jnt_qposadr[model.body_jntadr[body_id]]
    core.reset(data.qpos[qadr:qadr + 3].copy(), np.zeros(3), imu.read())

    return model, data, body_id, core, lc, imu


def sim():
    model, data, body_id, core, lc, imu = build()

    input_controller = InputController()
    # input_visualizer = InputVisualizer()
    state_visualizer = StateVisualizer()
    logger = Logger()

    mpc_active = False

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                step_start = time.time()
                dt = model.opt.timestep

                input_controller.update(dt)
                cmd = input_controller.get_input()
                # input_visualizer.update(cmd)

                imu.update(dt)
                s = core.estimate(dt, imu.read())

                # forward walking only: reverse / zero stick means stand
                if data.time >= config.REST_S:
                    v_mps, _ = util.map_input_to_command(cmd.x, cmd.y, MAX_SPEED_MM_S)
                    core.v_cmd_mps = max(float(v_mps), 0.0)
                else:
                    core.v_cmd_mps = 0.0

                state_visualizer.update(
                    gait=lc.current_gait.name,
                    leg_duty=lc.current_gait.duty,
                    vel_cmd_x=core.v_cmd_mps * 1e3,
                    vel_est_x=core.estimator.state.linear_vel[0] * 1e3,
                    vel_real=lc.body_speed(),
                    est_z=s.pos[2],
                    des_z=core.z_des,
                    lin_vel_z=core.state.linear_vel[2],
                    des_f_z=core.mpc.cfg.mass * 9.81 / 4,
                    f_z=np.round(core._f_world[0, 2], 1)
                )

                # Engage MPC once the robot has settled.
                if not mpc_active:
                    if data.time > config.SETTLE_TIME_S and np.linalg.norm(s.linear_vel) < config.SETTLE_VEL:
                        core.z_des = float(s.pos[2])
                        core.yaw_des = s.yaw
                        core._t_engaged = 0.0
                        mpc_active = True
                        mg4 = core.mpc.cfg.mass * 9.81 / 4
                        mpc.U_prev = np.tile(np.tile([0.0, 0.0, mg4], 4), core.mpc.N)

                        print(f"MPC engaged at t={data.time:.2f}s, z_des={core.z_des:.3f} m")
                        print(f"Base height: {data.xpos[body_id][2]:.3f} m")

                if mpc_active:
                    core.step(dt)
                    logger(core, data.time)

                lc.update(dt, core.estimator.state)

                mujoco.mj_step(model, data)
                viewer.sync()

                sleep = dt - (time.time() - step_start)
                if sleep > 0:
                    time.sleep(sleep)
    finally:
        # always release input / plot window and keep the log, even if the loop raises
        input_controller.stop()
        # input_visualizer.close()
        state_visualizer.close()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.save(str(LOG_PATH))


if __name__ == "__main__":
    sim()