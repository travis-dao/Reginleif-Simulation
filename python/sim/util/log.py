# sim/util/logger.py
import numpy as np


class Logger:
    """Logs MPC foot ground-reaction forces (world frame, N) plus the body roll and
    pitch (rad) from core.state, over time.

    Call it every sim tick, right after core.step(): log(core, data.time).
    A row is recorded only when core.last_result is a new, successful solve.
    """
    LEGS = ("FL", "FR", "BR", "BL")

    def __init__(self):
        self.t = []
        self.forces = []     # each (4, 3)
        self.swing = []      # each (4,) bool, True = leg airborne
        self.offsets = []    # each (4, 3), applied foot offsets (mm, leg frame)
        self.roll = []       # rad, core.state.roll
        self.pitch = []      # rad, core.state.pitch
        self.gait = []       # gait name at each sample
        self._last = None

    def __call__(self, core, t: float) -> None:
        res = core.last_result
        if res is None or res is self._last or not res.success:
            return
        self._last = res

        # per-leg stance flags from the gait-driven legs (True = on the ground)
        stance = core.lc.stance_flags()

        self.t.append(t)
        self.forces.append(np.array(res.u0.foot_ground_force, dtype=float).reshape(4, 3))
        self.swing.append(np.array([not s for s in stance], dtype=bool))
        self.offsets.append(np.array([[o.x, o.y, o.z] for o in core._offsets]))
        self.roll.append(float(core.state.roll))
        self.pitch.append(float(core.state.pitch))
        self.gait.append(core.lc.current_gait.name)

    def save(self, path: str = "log.npz") -> None:
        np.savez(path,
                 t=np.array(self.t),
                 forces=np.array(self.forces),     # (T, 4, 3)
                 swing=np.array(self.swing),       # (T, 4)
                 offsets=np.array(self.offsets),   # (T, 4, 3)
                 roll=np.array(self.roll),         # (T,) rad
                 pitch=np.array(self.pitch),       # (T,) rad
                 gait=np.array(self.gait))         # (T,) str
        print(f"saved {len(self.t)} samples to {path}")