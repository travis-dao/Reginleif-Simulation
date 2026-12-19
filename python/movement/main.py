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
from sim.disturbance import Disturbance
from input import StateVisualizer, InputController, InputVisualizer

LOG_PATH = PYTHON_DIR / "sim" / "log" / "main.npz"

START_HEIGHT = -Offset.neutral_foot_pos_lf[0].z * 1e-3 + 1      # includes ankle height

# walk test: after the MPC is fully ramped in, wait WALK_DELAY_S, walk at WALK_VEL (heading frame,
# x forward, y left) for WALK_TIME_S, then command zero (the gait stops and Core returns to STAND)
WALK_VEL = (0.07, 0.0)
YAW_RATE = np.deg2rad(20.0)   # rad/s at full stick
WALK_DELAY_S = 1.0
WALK_TIME_S = 6.0

START_DELAY_S = 0.25
VEL_LIMIT = 0.3


def build():
    util.build_sim_xml(src=config.SRC, dst=config.DST, start_height=START_HEIGHT)

    model = mujoco.MjModel.from_xml_path(config.DST)

    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)
    util.init_joints(model, data)
    mujoco.mj_forward(model, data)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    mass = float(model.body_subtreemass[body_id])
    print(f"mass={mass:.3f}")

    mpc = MPC(MPCConfig(
        dt=0.02, horizon=30,
        mass=mass, I_body=util.subtree_inertia(model, data, body_id), mu=0.4,
        f_min=0.0, f_max=float(G * mass / 4 * 2.3)
    ))
    # CoM offset in the body frame at the neutral pose (subtree CoM: matches the mass and inertia above)
    R_b = data.xmat[body_id].reshape(3, 3)
    c_body = R_b.T @ (data.subtree_com[body_id] - data.xpos[body_id])
    print("CoM offset in body frame [m]:", np.round(c_body, 4))
    lc = LegController(model, data, mass_kg=mass, com_offset_m=c_body, com_model=CoMModel(model, body_id))
    imu = Imu(model, data, "base_link")
    contact_detector = FootContactDetector(model)

    # z_des / z_neutral are latched from the measured standing height once the robot has settled.
    # Until then z_ref == z_neutral == 0, so the leg controller applies no height offset.
    core = Core(CoreConfig(mpc, lc, solve_period_s=0.02, ramp_s=0.25, start_delay_s=START_DELAY_S, vel_limit_mps=VEL_LIMIT, contact_detector=contact_detector))

    # start the estimator at the known spawn pose
    # (state.pos is the CoM, so initialise it at the CoM, not the body origin)
    core.reset(data.subtree_com[body_id].copy(), np.zeros(3), imu.read())

    return model, data, body_id, core, lc, imu


def sim():
    model, data, body_id, core, lc, imu = build()

    dist = Disturbance(model, data, "base_link")

    ld = slice(6, model.nv)      # assumes base_link has a freejoint first; adjust if not

    state_visualizer = StateVisualizer()
    input_controller = InputController()
    input_visualizer = InputVisualizer()
    logger = Logger()

    mpc_active = False
    z0 = 0.0
    t_ready = None
    t_walk = None          # time the walk command was issued
    t_hop = None
    walk_stopped = False
    prev_mode = core.mode
    fault_reported = False
    hop_log = []
    push_dbg = []

    # --- drift debug ---
    FOOT_GEOMS = [f"leg{i}_foot_link_geom" for i in range(4)]
    foot_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_GEOMS]
    assert all(g >= 0 for g in foot_gids), f"foot geom not found: {list(zip(FOOT_GEOMS, foot_gids))}"

    com0 = None          # true CoM xy at engage
    est0 = None          # estimated CoM xy at engage
    feet0 = None         # true foot xy at engage
    drift_log = []       # (t, true_com_xy, est_xy, feet_xy) for plotting later

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                step_start = time.time()
                dt = model.opt.timestep

                input = input_controller.get_input()
                input_visualizer.update(command=input)

                imu.update(dt)
                s = core.estimate(dt, imu.read())

                state_visualizer.update(
                    mode=core.mode,
                    state=core.state,
                    z_des=core.body_cmd.z_ref,
                    f_world=core.mpc_runner._f_world,
                    joint_damp=lc._damp_scale,
                    max_tau=np.round(np.abs(lc.last_tau_raw).max(), 3)
                )

                # Engage MPC once the robot has settled.
                if not mpc_active:
                    if data.time > config.SETTLE_TIME_S and np.linalg.norm(s.linear_vel) < config.SETTLE_VEL:
                        z0 = core.latch_height()
                        core.set_attitude(0.0, 0.1)
                        core.engage()                      # latches yaw/hold point and restarts the force ramp
                        mpc_active = True

                        com0 = data.subtree_com[body_id][:2].copy()
                        est0 = core.state.pos[:2].copy()
                        feet0 = data.geom_xpos[foot_gids][:, :2].copy()

                        print(f"MPC engaged at t={data.time:.2f}s, z0={z0:.3f} m")
                        print(f"Base height: {data.xpos[body_id][2]:.3f} m")

                if mpc_active:
                    # walk test: starts once the MPC is fully ramped in (Core also waits for this)
                    if lc.cmd.force_ramp >= 1.0:
                        if t_ready is None:
                            t_ready = data.time

                        # WALK TESTING
                        if t_walk is None and data.time - t_ready > WALK_DELAY_S:
                            core.set_velocity(WALK_VEL, 0.1)      # STAND -> PUSH -> WALK
                            t_walk = data.time
                            print(f"t={data.time:.2f} walk command {WALK_VEL}")
                            # dist.random_pushes(mag_range=(40, 50), interval=[0.5], duration=0.2)
                        elif t_walk is not None and not walk_stopped and data.time - t_walk > WALK_TIME_S:
                            core.set_velocity((0.0, 0.0))    # gait stops, then WALK -> STAND
                            walk_stopped = True
                            print(f"t={data.time:.2f} stop command")
                            # dist.stop_random()
                        
                        # JUMP TESTING
                        # if t_hop is None and data.time - t_ready > 1.0:
                        #     print(f"requesting hop")
                        #     dir = np.array([-1.0, -1.0]) / np.sqrt(2) # back right
                        #     core.request_hop(1.3, push_xy=150.0 * dir)
                        #     t_hop = data.time

                        # TURN TESTING
                        # core.set_velocity((0.0, 0.0), yaw_rate=-input.x * YAW_RATE)

                    # if core.hop.phase == 1:
                    #     print(f"max torque={lc.last_tau_raw.max()}")

                    core.sense(data)                         # measured foot contact -> touchdown gate
                    core.update(dt)

                    if int(data.time * 10) != int((data.time - dt) * 10):
                        cmd_f = core.mpc_runner._f_world[:, :2].sum(0)
                        f6 = np.zeros(6); real = np.zeros(2)
                        for i in range(data.ncon):
                            mujoco.mj_contactForce(model, data, i, f6)
                            real += data.contact[i].frame.reshape(3, 3).T[:2] @ f6[:3]
                        r = core.mpc_runner.last_result
                        print(f"t={data.time:.2f} cmd_fxy={np.round(cmd_f,2)} real_fxy={np.round(real,2)} "
                            f"fz={np.round(core.mpc_runner._f_world[:,2],1)} ok={r.success if r else None} "
                            f"yaw_err={core.motion_cmd.yaw - core.state.yaw:.3f} dCoM_x={(data.subtree_com[body_id][0]-com0[0])*1e3:.1f}mm")

                    if core.mode.name == "JUMP":
                        hop_log.append((data.time, data.subtree_com[body_id][2], data.xpos[body_id][2],
                                        float(core.touchdown.force_n.sum()), core.hop.phase.name))
                        if core.hop.phase.name == "PUSH":
                            push_dbg.append((np.abs(lc.last_tau_raw).max(), np.abs(lc.last_tau).max(), np.abs(data.qfrc_actuator[ld]).max(),
                                            np.abs(data.qfrc_passive[ld]).max()))
                    elif hop_log:                                   # first tick back in STAND: report once
                        a = np.array([(zc, zb, fn) for _, zc, zb, fn, _ in hop_log])
                        ph = np.array([p for *_, p in hop_log])
                        push, fl = ph == "PUSH", ph == "FLIGHT"
                        if push.any():
                            print(f"  truth: push normal force mean {a[push,2].mean():.0f} N, peak {a[push,2].max():.0f} N "
                                f"(commanded {core.hop.f_total:.0f} N)")
                            print(f"  truth: push peaks [last_tau_raw, last_tau, qfrc_actuator, qfrc_passive] = {np.round(np.max(push_dbg, axis=0), 2)}")
                        if fl.any():
                            print(f"  truth: apex above takeoff: CoM {a[fl,0].max() - a[fl,0][0]:.3f} m, "
                                f"trunk {a[fl,1].max() - a[fl,1][0]:.3f} m")
                        hop_log.clear(); push_dbg.clear()

                    if core.mode != prev_mode:
                        print(f"t={data.time:.2f} mode {prev_mode.name} -> {core.mode.name}")
                        prev_mode = core.mode
                    if core.touchdown.fault and not fault_reported:
                        print(f"t={data.time:.2f} FAULT: a foot never found the ground")
                        fault_reported = True

                    logger(core, data.time)

                lc.update(dt, core.estimator.state)

                dist.update()
                mujoco.mj_step(model, data)

                viewer.user_scn.ngeom = 0
                dist.draw(viewer)
                util.draw_arrow(viewer, model, data, core.mpc_runner._f_world, core.mpc.cfg.mass)
                util.draw_support(viewer, model, data, np.array(core.gait.scheduler.stance))

                viewer.sync()

                sleep = dt - (time.time() - step_start)
                if sleep > 0:
                    time.sleep(sleep if core.mode.name != "JUMP" else sleep * 1)
    finally:
        state_visualizer.close()
        input_controller.stop()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.save(str(LOG_PATH))


if __name__ == "__main__":
    sim()