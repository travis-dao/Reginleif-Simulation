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

build_sim_xml(cfg.SRC, cfg.DST, cfg.START_HEIGHT + 0.1)

model = mujoco.MjModel.from_xml_path(cfg.DST)

# Gravity disabled.
model.opt.gravity[:] = 0.0

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

mpc_cfg = MPCConfig(
    mass=float(model.body_subtreemass[body_id]),   # whole robot, not just the trunk
    I_body=subtree_inertia(model, data, body_id),  # base is level at t=0, so world axes == body axes
    mu=0.4,                                        # keep <= foot friction in the XML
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
_dofadr = model.jnt_dofadr[_jnt]
core.reset(data.qpos[_qadr:_qadr + 3].copy(), np.zeros(3), imu.read())

# Spawn pose of the free joint (pos + quat), used to hold the base in place.
HOLD_QPOS = data.qpos[_qadr:_qadr + 7].copy()

def hold_base():
    """Pin the base at its spawn pose and zero its velocity."""
    data.qpos[_qadr:_qadr + 7] = HOLD_QPOS
    data.qvel[_dofadr:_dofadr + 6] = 0.0

input_controller = InputController()
# input_visualizer = InputVisualizer()
state_visualizer = StateVisualizer()
logger = Logger()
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
            # s = core.estimate(dt, imu.read())   # keep: leg ctx (Raibert) uses the estimated velocity
            s = core.estimate(dt, NoAccel(imu.read()))

            input = input_controller.get_input()
            if cfg.REST_S <= data.time:
                core.v_cmd_mps, core.wz_cmd_rps = map_input_to_command(input.x, input.y, 80)
            else:
                core.v_cmd_mps, core.wz_cmd_rps = 0.0, 0.0

            if NOMINAL_ONLY:
                # what Core.step/_update_mode would normally do, minus the MPC
                lc.set_body_command(core.v_cmd_mps / 1e-3, core.wz_cmd_rps)
                if abs(core.v_cmd_mps) > 1e-3 or abs(core.wz_cmd_rps) > 1e-3:
                    lc.request_start()
                else:
                    lc.request_stop()
            else:
                if not mpc_active and data.time > cfg.SETTLE_TIME_S and np.linalg.norm(s.linear_vel) < cfg.SETTLE_VEL:
                    core.z_des = float(s.pos[2]); core.yaw_des = s.yaw
                    mpc_active = True; core._t_engaged = 0.0
                if mpc_active:
                    core.step(dt)
                    logger(core, data.time)

            state_visualizer.update(
                gait=lc.gait.name,
                vel_cmd=core.v_cmd_mps * 1e3,
                vel_est=core.estimator.state.linear_vel[0] * 1e3,
                leg_duty=lc.gait.duty,
                ctx_plan_vx=lc.ctx.plan_vx,
                ctx_plan_vy=lc.ctx.plan_vy,
                ctx_vx=lc.ctx.vx,
                ctx_vy=lc.ctx.vy,
                FL_target_y=lc.legs[0].foot_state.target.y,
                lc_vy_f=lc._vy_f,
                state_lin_vel_x=core.state.linear_vel[0],
                state_lin_vel_y=core.state.linear_vel[1]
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
    logger.save("python/sim/log/trajectory.npz")