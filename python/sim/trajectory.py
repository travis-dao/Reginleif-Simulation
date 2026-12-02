# mjpython python/sim/trajectory.py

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
from input import InputController, InputVisualizer, StateVisualizer

util.build_sim_xml(config.SRC, config.DST, config.START_HEIGHT)

model = mujoco.MjModel.from_xml_path(config.DST)
data = mujoco.MjData(model)

# Gravity disabled.
model.opt.gravity[:] = 0.0

mujoco.mj_resetData(model, data)
util.init_joints(model, data)
mujoco.mj_forward(model, data)

body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

mpc_config = MPCConfig(
    mass=float(model.body_subtreemass[body_id]), I_body=util.subtree_inertia(model, data, body_id), mu=0.4,
    # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
    Q_diag=np.array([10, 10, 20, 
                     0, 0, 50, 
                     1, 1, 1, 
                     50, 5, 5, 
                     0]),
    R_weight=1e-2, # larger = smoother forces, less chatter
)
mpc = MPC(mpc_config)
lc = LegController(model, data, mass_kg=float(model.body_subtreemass[body_id]))
imu = Imu(model, data, "base_link")

# z_des is latched from the measured standing height once the robot has settled
core = Core(mpc, lc, z_des_m=0.03, solve_period_s=0.02, ramp_s=0.1)

# start the estimator at the known spawn pose (the estimate lives in this world frame from here on)
_jnt = model.body_jntadr[body_id]
_qadr = model.jnt_qposadr[_jnt]
core.reset(data.qpos[_qadr:_qadr + 3].copy(), np.zeros(3), imu.read())

hold_base = util.make_hold_base(model, data)

input_controller = InputController()
# input_visualizer = InputVisualizer()
state_visualizer = StateVisualizer()
NOMINAL_ONLY = True   # just watch the open-loop gait

class NoAccel:
    def __init__(self, d): self._d = d
    def __getattr__(self, k):
        if k == "accel_m_s2": return None
        return getattr(self._d, k)


def sim():
    mpc_active = False

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep

            input_controller.update(dt)
            imu.update(dt)
            # s = core.estimate(dt, imu.read())
            s = core.estimate(dt, NoAccel(imu.read()))

            input = input_controller.get_input()
            if config.REST_S <= data.time:
                core.v_cmd_mps, _ = util.map_input_to_command(input.x, input.y, 80)
            else:
                core.v_cmd_mps, _ = 0.0, 0.0

            if NOMINAL_ONLY:
                # what Core.step/_update_mode would normally do, minus the MPC
                lc.set_body_command(core.v_cmd_mps * 1e3)
                if abs(core.v_cmd_mps) > 1e-3:
                    lc.request_start()
                else:
                    lc.request_stop()
            else:
                if not mpc_active and data.time > config.SETTLE_TIME_S and np.linalg.norm(s.linear_vel) < config.SETTLE_VEL:
                    core.z_des = float(s.pos[2]); core.yaw_des = s.yaw
                    mpc_active = True; core._t_engaged = 0.0
                if mpc_active:
                    core.step(dt)

            state_visualizer.update(
                gait=lc.current_gait.name,
                leg_duty=lc.current_gait.duty,
                vel_cmd_x=core.v_cmd_mps * 1e3,
                vel_est_x=core.estimator.state.linear_vel[0] * 1e3,
                leg0_pos=lc.legs[0].get_current_leg_pos()
            )

            lc.update(dt, core.estimator.state)
            mujoco.mj_step(model, data)
            hold_base()
            mujoco.mj_forward(model, data)
            viewer.sync()
            sleep = dt - (time.time() - step_start)
            if sleep > 0:
                time.sleep(sleep)

if __name__ == "__main__":
    sim()

    input_controller.stop()
    # input_visualizer.close()
    state_visualizer.close()