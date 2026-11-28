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

from movement.leg.leg_controller import LegController
from movement.motion.mpc import MPC, MPCConfig
from movement.motion.core import Core
from movement.motion.imu import Imu
from sim.util.build_sim_xml import build_sim_xml, subtree_inertia
import sim.config as cfg
from sim.util.input_map import map_input_to_command
from input.input import InputController
from input.visualizer import InputVisualizer, StateVisualizer
from sim.util.log import Logger

build_sim_xml(cfg.SRC, cfg.DST, cfg.START_HEIGHT)

model = mujoco.MjModel.from_xml_path(cfg.DST)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

# print(f"mass={float(model.body_subtreemass[body_id])}")
mpc_cfg = MPCConfig(
    mass=float(model.body_subtreemass[body_id]),   # whole robot, not just the trunk
    I_body=subtree_inertia(model, data, body_id),  # base is level at t=0, so world axes == body axes
    # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
    Q_diag=np.array([10, 10, 20, 
                     0, 0, 50, 
                     1, 1, 1, 
                     50, 5, 5, 
                     0]),
    R_weight=1e-2, # larger = smoother forces, less chatter
)
mpc = MPC(mpc_cfg)
lc = LegController(model, data)
imu = Imu(model, data, "base")

# z_des is latched from the measured standing height once the robot has settled
core = Core(mpc, lc, z_des_m=0.03, solve_period_s=0.02, gain_mm_per_n=cfg.MPC_GAIN, ramp_s=0.1)

# start the estimator at the known spawn pose (the estimate lives in this world frame from here on)
_jnt = model.body_jntadr[body_id]
_qadr = model.jnt_qposadr[_jnt]
core.reset(data.qpos[_qadr:_qadr + 3].copy(), np.zeros(3), imu.read())

input_controller = InputController()
# input_visualizer = InputVisualizer()
state_visualizer = StateVisualizer()
logger = Logger()

class NoAccel:
    def __init__(self, d): self._d = d
    def __getattr__(self, k):
        if k == "accel_m_s2": return None
        return getattr(self._d, k)

def sim():
    mpc_active = False

    # --- hold-in-air setup ---
    jnt = model.body_jntadr[body_id]
    qadr = model.jnt_qposadr[jnt]      # 7 entries: x y z qw qx qy qz
    vadr = model.jnt_dofadr[jnt]       # 6 entries: vx vy vz wx wy wz
    held_qpos = data.qpos[qadr:qadr + 7].copy()
    held_qpos[2] += cfg.START_HEIGHT    # lift the body above its spawn pose
    holding = True

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            # sat = np.abs(data.actuator_force) >= 0.99 * model.actuator_forcerange[:, 1]
            # print([model.actuator(i).name for i in np.where(sat)[0]])
            step_start = time.time()
            dt = model.opt.timestep

            # Pin the base while in the rest period
            if holding:
                if data.time < cfg.REST_S:
                    data.qpos[qadr:qadr + 7] = held_qpos
                    data.qvel[vadr:vadr + 6] = 0.0
                else:
                    holding = False   # release: the robot drops and lands

            input_controller.update(dt)
            command = input_controller.get_input()
            # lc.run_enabled = input_controller.get_key("e")
            # input_visualizer.update(command)

            imu.update(dt)
            # s = core.estimate(dt, imu.read())
            s = core.estimate(dt, NoAccel(imu.read()))

            input = input_controller.get_input()
            if cfg.REST_S <= data.time:
                core.v_cmd_mps, core.wz_cmd_rps = map_input_to_command(input.x, input.y, 80)
            else:
                core.v_cmd_mps = 0.0

            
            state_visualizer.update(
                gait=lc.gait.name,
                vel_cmd=core.v_cmd_mps * 1e3,
                vel_est=core.estimator.state.linear_vel[0] * 1e3,
                leg_duty=lc.gait.duty,
                solve_time_s=core.last_result.solve_time_ms * 1e-3 if core.last_result else -1.0
            )

            # Engage MPC once the robot has settled.
            if not mpc_active:
                if (data.time > cfg.SETTLE_TIME_S and np.linalg.norm(s.linear_vel) < cfg.SETTLE_VEL):
                    core.z_des = float(s.pos[2])
                    core.yaw_des = s.yaw
                    mpc_active = True
                    core._t_engaged = 0.0

                    print(f"MPC engaged at t={data.time:.2f}s, z_des={core.z_des:.3f} m")
                    print(f"Base height: {data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_rot")][2]:.3f} m")

            if mpc_active:
                core.step(dt)
                logger(core, data.time)

            lc.update(dt, core.estimator.state)

            mujoco.mj_step(model, data)
            viewer.sync()
            sleep = dt - (time.time() - step_start)
            if sleep > 0:
                time.sleep(sleep)

if __name__ == "__main__":
    sim()

    input_controller.stop()
    # input_visualizer.close()
    state_visualizer.close()
    core.close()
    logger.save("python/sim/log/main.npz")