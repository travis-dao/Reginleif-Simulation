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

import copy, pickle

LOG_PATH = PYTHON_DIR / "sim" / "log" / "main.npz"

START_HEIGHT = -Offset.neutral_foot_pos_lf[0].z * 1e-3 + 1      # includes ankle height

# walk test: after the MPC is fully ramped in, wait WALK_DELAY_S, walk at WALK_VEL (heading frame,
# x forward, y left) for WALK_TIME_S, then command zero (the gait stops and Core returns to STAND)
YAW_RATE = np.deg2rad(40.0)   # rad/s at full stick
WALK_DELAY_S = 1.0
WALK_TIME_S = 10.0

START_DELAY_S = 0.5
VEL_LIMIT = 0.5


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
    print(f"walk speed={WALK_SPEED_M:5f}, run speed={RUN_SPEED_M:5f}")

    mpc = MPC(MPCConfig(
        dt=0.02, horizon=30,
        mass=mass, I_body=util.subtree_inertia(model, data, body_id), mu=0.4,
        f_min=0.0, f_max=float(mass * G * 2.5 / 4)
    ))
    MPC_CONFIGS["run"] = replace(RUN_CONFIG, f_max=mass * G * 0.75)
    # CoM offset in the body frame at the neutral pose (subtree CoM: matches the mass and inertia above)
    R_b = data.xmat[body_id].reshape(3, 3)
    c_body = R_b.T @ (data.subtree_com[body_id] - data.xpos[body_id])
    lc = LegController(model, data, mass_kg=mass, com_offset_m=c_body, com_model=CoMModel(model, body_id))
    imu = Imu(model, data, "base_link", gyro_sensor="imu_ang_vel", accel_sensor="imu_lin_acc")
    contact_detector = FootContactDetector(model)

    # z_des / z_neutral are latched from the measured standing height once the robot has settled.
    core = Core(CoreConfig(mpc, lc, solve_period_s=0.02, ramp_s=0.25, start_delay_s=START_DELAY_S, 
                           walk_accel_mps2=0.5, vel_limit_mps=VEL_LIMIT, 
                           contact_detector=contact_detector,  walk_gait="walk", run_gait="run",
                           residual=True, k_pos=8.0, dv_max=0.2))
    core.reset(data.subtree_com[body_id].copy(), np.zeros(3), imu.read())

    return model, data, body_id, core, lc, imu

def report_estimator(log):
    if not log:
        return
    active, p_true, p_est, v_true, v_est = map(np.array, zip(*log))
    if not active.any():
        print("estimator: MPC never engaged, nothing to report")
        return

    # skip the settling period
    p_true, p_est, v_true, v_est = (a[active] for a in (p_true, p_est, v_true, v_est))

    for name, err, unit in (("pos", (p_est - p_true) * 1000, "mm"),
                            ("vel", (v_est - v_true) * 1000, "mm/s")):
        print(f"\nestimator {name} error [{unit}]  (est - true)")
        print(f"  {'':8}{'x':>9}{'y':>9}{'z':>9}")
        for label, row in (("bias", err.mean(axis=0)),
                           ("rmse", np.sqrt((err**2).mean(axis=0))),
                           ("max abs", np.abs(err).max(axis=0)),
                           ("final", err[-1])):
            print(f"  {label:8}" + "".join(f"{v:9.1f}" for v in row))
        print(f"  3D rmse: {np.sqrt((err**2).sum(axis=1).mean()):.1f} {unit}")

    dist = np.linalg.norm(np.diff(p_true[:, :2], axis=0), axis=1).sum()
    drift = np.linalg.norm(p_est[-1, :2] - p_true[-1, :2])
    if dist > 0.1:
        print(f"\nxy drift: {drift*1000:.0f} mm over {dist:.2f} m ({100*drift/dist:.1f}%)")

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
    cmd_v = -1.0
    t_walk = None          # time the walk command was issued
    walk_stopped = False
    was_two = False
    stats = []
    estimator_log = []
    replay_log = []
    late_t = np.zeros(4)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                step_start = time.time()
                dt = model.opt.timestep

                input = input_controller.get_input()
                input_visualizer.update(command=input)

                imu.update(dt)
                imu_data = imu.read()
                s = core.estimate(dt, imu_data)

                mujoco.mj_subtreeVel(model, data)      # fills data.subtree_linvel
                estimator_log.append((
                    mpc_active,
                    data.subtree_com[body_id].copy(),     # true pos
                    np.array(core.state.pos),             # est pos (np.array copies)
                    data.subtree_linvel[body_id].copy(),  # true vel
                    np.array(core.state.linear_vel),      # est vel
                ))
                replay_log.append((dt, copy.deepcopy(imu_data), core.estimator._foot_rel_body().copy(),
                                np.array(core.estimator.cfg.stance_fn(), dtype=bool),
                                data.subtree_com[body_id].copy(), data.subtree_linvel[body_id].copy(),
                                mpc_active,
                                core.scheduler.gait.trust_s))

                state_visualizer.update(
                    mode=core.mode,
                    state=core.state,
                    z_des=core.body_cmd.z_ref,
                    f_world=core.mpc_runner._f_world,
                    joint_damp=lc._damp_scale,
                    max_tau=np.round(np.abs(lc.last_tau_raw).max(), 3),
                    accel_z=imu.accel_m_s2[2], # should be ~9.81
                    cmd_v=cmd_v,
                    stance_v_des=lc.v_des_dbg,
                    walk_gait=core.scheduler.gait.name,
                    duty=core.gait.duty_dbg,
                    period=core.gait.period_dbg,
                    com_lag_x_dbg=core.com.lag_x_dbg,
                    swing_err=np.round(core.swing_err.max(), 3),
                    lean=core._lean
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
                        print(f"Max MPC force: {core.mpc.f_max}")

                if mpc_active:
                    # walk test: starts once the MPC is fully ramped in (Core also waits for this)
                    if lc.cmd.force_ramp >= 1.0:
                        # print(f"{core.touchdown.force_n}")
                        # print(f"{core.scheduler.late}") # results -> front legs are late
                        # print(f"{core.swing_err}")
                        # print(np.round(core.touchdown.force_n, 1), core.touchdown.contact)
                        if t_ready is None:
                            t_ready = data.time

                        # WALK TESTING
                        if t_walk is None and data.time - t_ready > WALK_DELAY_S:
                            t_walk = data.time
                        if t_walk is not None and not walk_stopped:
                            cmd_v = min(RUN_SPEED_M, WALK_SPEED_M + 0.033 * (data.time - t_walk))   # about 3.3 s ramp
                            # cmd_v = WALK_SPEED_M
                            core.set_velocity((cmd_v, 0.0))
                            if data.time - t_walk > WALK_TIME_S:
                                core.set_velocity((0.0, 0.0))
                                walk_stopped = True
                        if walk_stopped:
                            break
                        
                        # JUMP TESTING
                        # if input.jump and data.time - t_ready > 1.0 and core.hop.phase == HopPhase.DONE:
                        #     print(f"requesting hop")
                        #     dir = np.array([input.y, -input.x]) / np.sqrt(2) # back right
                        #     core.request_hop(1.3, push_xy=150.0 * dir)
                        #     t_hop = data.time

                        # TURN TESTING
                        # core.set_velocity((0.0, 0.0), yaw_rate=-input.x * YAW_RATE)

                    # if core.hop.phase == 1:
                    #     print(f"max torque={lc.last_tau_raw.max()}")

                    core.sense(data)                         # measured foot contact -> touchdown gate
                    prog = core.scheduler.swing_progress()
                    core.update(dt)

                    if core.mode.name == "WALK" and core.scheduler.gait.name == "run" and data.time - t_walk < 3.0:
                        st = core.scheduler.stance
                        if not st[2]:  # BR in the air
                            f = foot_pos_world(core.state, core.lc.foot_pos_body_m())
                            u = f[3, :2] - f[1, :2]                      # FR -> BL
                            n = np.array([-u[1], u[0]]) / np.linalg.norm(u)
                            if n @ [np.cos(core.state.yaw), np.sin(core.state.yaw)] < 0:
                                n = -n
                            ahead = n @ (core.state.pos[:2] - f[1, :2])  # negative = CoM behind the line
                            print(f"t={data.time - t_walk:.3f} FL_down={st[0]} FL_contact={core.touchdown.contact[0]} "
                                f"ahead={ahead*1000:+.0f}mm pitch={core.state.pitch:.3f} "
                                f"fz={np.round(core.mpc_runner.f_world[:, 2], 1)}")

                    # for i in np.flatnonzero(core.scheduler.touchdown):
                    #     print(i, round(float(prog[i]), 2), bool(core.touchdown.contact[i]))

                    # st = np.flatnonzero(core.scheduler.stance)
                    # two = len(st) == 2
                    # if two and not was_two:
                    #     f = foot_pos_world(core.state, core.lc.foot_pos_body_m())
                    #     u = f[st[1], :2] - f[st[0], :2]
                    #     n = np.array([-u[1], u[0]]) / np.linalg.norm(u)
                    #     h = np.array([np.cos(core.state.yaw), np.sin(core.state.yaw)])
                    #     n = n if n @ h > 0 else -n
                    #     ahead = n @ (data.subtree_com[body_id][:2] - f[st[0], :2])
                    #     print(f"legs={st.tolist()} late={core.scheduler.late.astype(int).tolist()} "
                    #         f"ahead={ahead*1000:+.0f}mm lag_x={core.com.lag_x_dbg*1000:+.0f}mm "
                    #         f"v_ref={h @ core.com.v_ref:.3f} v={h @ data.qvel[:2]:.3f}")
                    # was_two = two

                    # late = core.scheduler.late
                    # for i in np.flatnonzero((late_t > 0) & ~late):
                    #     print(f"leg {i} late {late_t[i]*1000:.0f} ms")
                    # late_t = np.where(late, late_t + dt, 0.0)

                    if core.mode.name == "WALK" and data.time - t_walk > 4.0 and not walk_stopped:
                        h = np.array([np.cos(core.state.yaw), np.sin(core.state.yaw)])
                        stats.append((h @ data.qvel[:2] - cmd_v, core.com.lag, core.state.roll, core.state.pitch - 0.1)) # 0.1 = pitch cmd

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
                    time.sleep(sleep if core.mode.name != "WALK" else sleep * 1)
    finally:
        report_estimator(estimator_log)
        with open(PYTHON_DIR / "sim" / "log" / "est_replay.pkl", "wb") as f:
            pickle.dump(replay_log, f)
        if stats:
            a = np.array(stats)
            print("mean speed error", a[:, 0].mean())
            print("rms speed err, lag, roll, pitch", np.sqrt((a**2).mean(axis=0)))
        state_visualizer.close()
        input_controller.stop()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.save(str(LOG_PATH))


if __name__ == "__main__":
    sim()