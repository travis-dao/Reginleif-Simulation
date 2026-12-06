# sim/util/logger.py
import numpy as np


class Logger:
    """Logs, per leg, the MPC ground-reaction force and the measured foot position relative
    to that leg's hip.

    forces    (T, 4, 3)  MPC foot ground-reaction force, world frame [N]
    foot_hip  (T, 4, 3)  measured foot position in the leg (hip) frame [m]; its axes are
                         parallel to the body axes

    Call it every sim tick, right after core.update(): log(core, data.time).
    A row is recorded only when core.last_result is a new, successful solve.
    Leg order: FL, FR, BR, BL.
    """
    LEGS = ("FL", "FR", "BR", "BL")

    def __init__(self):
        self.t = []
        self.forces = []     # each (4, 3)
        self.foot_hip = []   # each (4, 3)
        self._last = None

    def __call__(self, core, t: float) -> None:
        res = core.last_result
        if res is None or res is self._last or not res.success:
            return
        self._last = res

        # _foot_lf[i] is the FK foot position in the leg frame, in mm (Vec3)
        foot = np.array([[p.x, p.y, p.z] for p in core.lc._foot_lf], dtype=float) * 1e-3

        self.t.append(t)
        self.forces.append(np.array(res.u0.foot_ground_force, dtype=float).reshape(4, 3))
        self.foot_hip.append(foot)

    def save(self, path: str = "log.npz") -> None:
        np.savez(path,
                 t=np.array(self.t),                  # (T,)
                 forces=np.array(self.forces),        # (T, 4, 3) N, world frame
                 foot_hip=np.array(self.foot_hip))    # (T, 4, 3) m, hip/leg frame
        print(f"saved {len(self.t)} samples to {path}")