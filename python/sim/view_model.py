from pathlib import Path

import mujoco
import mujoco.viewer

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

base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

mujoco.mj_resetData(model, data)

# model.opt.gravity[:] = [0.0, 0.0, 0.0]

mujoco.mj_forward(model, data)

print(f"Model has {model.njnt} joints", flush=True)
print("Joint types:", [(model.joint(j).name, int(model.jnt_type[j])) for j in range(model.njnt)], flush=True)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():

        mujoco.mj_step(model, data)
        viewer.sync()