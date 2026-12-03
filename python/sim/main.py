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
from input import StateVisualizer

LOG_PATH = PYTHON_DIR / "sim" / "log" / "main.npz"
MAX_SPEED_MM_S = 80          # full-stick forward speed passed to map_input_to_command
LOADED_FZ_N = 1.5            # measured foot normal force above this counts as "loaded" (touchdown)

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

LEG_NAMES = ["FL", "FR", "BR", "BL"]

def leg_debug(lc):
    out = {}
    for name, leg in zip(LEG_NAMES, lc.legs):
        out[f"{name}.leg_state"] = leg.leg_state
        out[f"{name}.foot_curr"] = leg.foot_state.curr
        out[f"{name}.foot_target"] = leg.foot_state.target
    return out

def build():
    util.build_sim_xml(src=config.SRC, dst=config.DST, start_height=START_HEIGHT)

    model = mujoco.MjModel.from_xml_path(config.DST)

    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)
    util.init_joints(model, data)
    mujoco.mj_forward(model, data)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    mass = float(model.body_subtreemass[body_id])

    print(f"mass={mass}")

    mpc = MPC(MPCConfig(
        mass=mass, I_body=util.subtree_inertia(model, data, body_id), mu=0.4,
        # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
        # (overwritten by gait.mpc_Q once the scheduler's gait is synced)
        Q_diag=np.array([10, 10, 20,
                         0, 0, 50,
                         1, 1, 1,
                         50, 5, 5,
                         0]),
    ))
    # event-driven scheduler (STAND / WALK); contact is fed back from the sim each tick
    lc = LegController(model, data, mass_kg=mass)
    imu = Imu(model, data, "base_link")

    # z_des is latched from the measured standing height once the robot has settled
    core = Core(mpc, lc, z_des_m=0.0, ramp_s=0.5, solve_period_s=0.02, gait=GAITS["walk"])

    # start the estimator at the known spawn pose (the estimate lives in this world frame from here on)
    qadr = model.jnt_qposadr[model.body_jntadr[body_id]]
    core.reset(data.qpos[qadr:qadr + 3].copy(), np.zeros(3), imu.read())

    return model, data, body_id, core, lc, imu


def sim():
    model, data, body_id, core, lc, imu = build()

    state_visualizer = StateVisualizer()
    logger = Logger()

    mpc_active = False

    prev_sw = [False] * 4
    t_lift = [0.0] * 4

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                step_start = time.time()
                dt = model.opt.timestep

                imu.update(dt)
                s = core.estimate(dt, imu.read())

                core.v_cmd_mps = 0.14 if (mpc_active and lc._force_ramp >= 1.0 and data.time >= config.REST_S) else 0.0

                state_visualizer.update(
                    # core
                    state=core.state,                      # Mode.STAND / Mode.WALK
                    z_des=core.z_des,
                    # leg_controller
                    lc_v=lc._v,
                    moving_gait=lc.moving_gait.name,
                    f_world=lc._f_world,                  # 4 rows, one per foot
                    # existing
                    gait=lc.current_gait.name,
                    leg_duty=lc.current_gait.duty,
                    vel_cmd_x=core.v_cmd_mps * 1e3,
                    vel_est_x=core.estimator.state.linear_vel[0] * 1e3,
                    vel_real=lc.body_speed(),
                    est_z=s.pos[2],
                    lin_vel_z=core.state.linear_vel[2],
                    des_f_z=core.mpc.cfg.mass * 9.81 / 4,
                    # all four legs
                    **leg_debug(lc),
                )

                # Engage MPC once the robot has settled.
                if not mpc_active:
                    if data.time > config.SETTLE_TIME_S and np.linalg.norm(s.linear_vel) < config.SETTLE_VEL:
                        core.z_des = float(s.pos[2])
                        core.yaw_des = s.yaw
                        core._t_engaged = 0.0
                        mpc_active = True

                        print(f"MPC engaged at t={data.time:.2f}s, z_des={core.z_des:.3f} m")
                        print(f"Base height: {data.xpos[body_id][2]:.3f} m")
                        print("z_est", s.pos[2], "z_true", data.qpos[2], "z_des", core.z_des, "neutral_hip_z", -Offset.neutral_foot_pos_lf[0].z * 1e-3)

                if mpc_active:
                    core.step(dt)
                    if (int(data.time * 20) != int((data.time - dt) * 20)):
                        f = core._f_world
                        print(f"t={data.time:.2f} ramp={lc._force_ramp:.2f}")
                        print("  sum fz", round(f[:, 2].sum(), 1), "mg", round(core.mpc.cfg.mass * 9.81, 1),
                            "| fz", np.round(f[:, 2], 1), "| fxy/fz", np.round(np.hypot(f[:, 0], f[:, 1]) / np.maximum(f[:, 2], 1e-6), 2))
                    logger(core, data.time)

                # measured touchdown: drives the sequential scheduler (on hardware, estimate from joint torque)
                feet, _ = contact_report(model, data)
                loaded = [bool(feet[i][2] > LOADED_FZ_N) for i in range(4)]
                lc.update(dt, core.estimator.state, loaded)

                for i, leg in enumerate(lc.legs):
                    sw = not leg.is_grounded()
                    if sw and not prev_sw[i]:
                        t_lift[i] = data.time
                    if prev_sw[i] and not sw:
                        st = core.estimator.state
                        print(f"t={data.time:.2f} {LEG_NAMES[i]} down after {data.time - t_lift[i]:.2f}s "
                            f"(t_swing={lc.scheduler.t_swing:.2f}) "
                            f"roll={np.degrees(st.roll):.1f} pitch={np.degrees(st.pitch):.1f} "
                            f"v_est={np.round(st.linear_vel, 3)} v_true={np.round(data.qvel[:3], 3)}")
                    prev_sw[i] = sw

                mujoco.mj_step(model, data)
                viewer.sync()

                sleep = dt - (time.time() - step_start)
                if sleep > 0:
                    time.sleep(sleep)
    finally:
        state_visualizer.close()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.save(str(LOG_PATH))


if __name__ == "__main__":
    sim()