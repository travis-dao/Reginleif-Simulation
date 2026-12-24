from typing import Optional

import numpy as np
from dataclasses import dataclass, replace

@dataclass
class StateMPCConfig:
    Q_diag: np.ndarray                  # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
    R_weight: float                     # higher = lower GRF
    W: float                            # higher = smoother force
    f_max: Optional[float] = None       # per-foot normal force limit [N]; None -> MPCConfig.f_max

STAND_CONFIG = StateMPCConfig(
    np.array([20, 30, 50,
              500, 500, 50,
              1, 1, 1,
              40, 5, 5,
              0]),
    1e-4, 1e-2
)

WALK_CONFIG = StateMPCConfig(
    np.array([5, 40, 100,     # roll, pitch, yaw
              30, 30, 50,      # x, y, z
              1, 1, 1,         # wx, wy, wz
              60, 20, 5,       # vx, vy, vz
              0]),
    1e-5, 2e-3
)
# Same weights as walking; two feet carry the body at duty ~0.5, so f_max must come up (set it where the mass is known):
#   MPC_CONFIGS["run"] = replace(RUN_CONFIG, f_max=1.0 * G * mass)

RUN_CONFIG = StateMPCConfig(
    np.array([5, 40, 100,     # roll, pitch, yaw
              30, 30, 50,      # x, y, z
              1, 1, 1,         # wx, wy, wz
              100, 10, 5,       # vx, vy, vz
              0]),
    1e-6, 2e-3
)

# gait name -> MPC weights; Core looks this up (STAND mode always uses "stand")
MPC_CONFIGS = {"stand": STAND_CONFIG, "walk": WALK_CONFIG, "run": RUN_CONFIG}