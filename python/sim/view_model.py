from pathlib import Path

import mujoco
import mujoco.viewer
import time

import sys
from pathlib import Path

# Add the python/ directory to the module search path.
PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))

from sim.util.build_sim_xml import build_sim_xml
import sim.config as cfg

build_sim_xml(cfg.SRC, cfg.DST)

model = mujoco.MjModel.from_xml_path(cfg.DST)
data = mujoco.MjData(model)

base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

mujoco.mj_resetData(model, data)

model.opt.gravity[:] = [0.0, 0.0, 0.0]

mujoco.mj_forward(model, data)

print(f"Model has {model.njnt} joints", flush=True)
print("Joint types:", [(model.joint(j).name, int(model.jnt_type[j])) for j in range(model.njnt)], flush=True)

_jnt = model.body_jntadr[base_id]
_qadr = model.jnt_qposadr[_jnt]
_dofadr = model.jnt_dofadr[_jnt]

# Spawn pose of the free joint (pos + quat), used to hold the base in place.
HOLD_QPOS = data.qpos[_qadr:_qadr + 7].copy()

def hold_base():
    """Pin the base at its spawn pose and zero its velocity."""
    data.qpos[_qadr:_qadr + 7] = HOLD_QPOS
    data.qvel[_dofadr:_dofadr + 6] = 0.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = time.time()
        dt = model.opt.timestep

        mujoco.mj_step(model, data)
        hold_base()
        mujoco.mj_forward(model, data)
        viewer.sync()
        sleep = dt - (time.time() - step_start)
        if sleep > 0:
            time.sleep(sleep)