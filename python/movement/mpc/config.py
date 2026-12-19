import numpy as np
from dataclasses import dataclass

@dataclass
class StateMpcConfig:
    Q_diag: np.ndarray # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
    R_weight: float
    W: float

STAND_CONFIG = StateMpcConfig(
    np.array([20, 30, 50,
              500, 500, 50,
              1, 1, 1,
              40, 5, 5,
              0]),
    1e-4, 1e-2
)

WALK_CONFIG = StateMpcConfig(
    np.array([10, 30, 50,
              1, 1, 50,
              1, 1, 1,
              40, 5, 30,
              0]),
    1e-6, 2e-3
)