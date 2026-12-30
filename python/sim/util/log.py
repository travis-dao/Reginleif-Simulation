# sim/util/logger.py
import numpy as np

class Logger:
    """Log MPC diagnostics and measured foot positions.

    forces          (T, 4, 3)  MPC ground-reaction forces, world frame [N]
    foot_hip        (T, 4, 3)  measured foot positions in each leg frame [m]
    pos_z           (T,)       measured body height [m]
    z_ref           (T,)       commanded body height [m]
    vz              (T,)       measured vertical velocity [m/s]
    roll/pitch/yaw  (T,)       body attitude [rad]
    success         (T,)       whether the corresponding MPC solve succeeded
    fz_sum          (T,)       sum of the four commanded vertical ground forces [N]
    mg              (T,)       robot weight [N]
    stance          (T, 4)     feet in stance phase

    Call every sim tick, right after core.update(): log(core, data.time).
    A sample is recorded once per new MPC result, including failed solves.
    Leg order: FL, FR, BR, BL.
    """
    LEGS = ("FL", "FR", "BR", "BL")
    G = 9.81

    def __init__(self, mass_kg: float = 5.6733):
        self.mass_kg = float(mass_kg)
        self.t = []
        self.forces = []
        self.foot_hip = []
        self.pos_z = []
        self.z_ref = []
        self.roll = []
        self.pitch = []
        self.yaw = []
        self.success = []
        self.fz_sum = []
        self.mg = []
        self.stance = []
        self._last = None

    def __call__(self, core, t: float) -> None:
        res = core.mpc_runner.last_result
        if res is None or res is self._last:
            return
        self._last = res

        success = bool(res.success)
        if success:
            forces = np.asarray(res.u0.foot_ground_force, dtype=float).reshape(4, 3)
            # _foot_lf contains FK foot positions in mm (Vec3).
            foot = np.array([[p.x, p.y, p.z] for p in core.lc._foot_lf], dtype=float) * 1e-3
            fz_sum = float(np.sum(forces[:, 2]))
        else:
            # A failed solve may not provide a valid control input.
            forces = np.full((4, 3), np.nan)
            foot = np.full((4, 3), np.nan)
            fz_sum = np.nan

        weight = self.mass_kg * self.G
        self.t.append(float(t))
        self.forces.append(forces)
        self.foot_hip.append(foot)
        self.pos_z.append(float(core.state.pos[2]))
        self.z_ref.append(float(core.cmd.z_des_m))
        self.roll.append(float(core.state.roll))
        self.pitch.append(float(core.state.pitch))
        self.yaw.append(float(core.state.yaw))
        self.success.append(success)
        self.fz_sum.append(fz_sum)
        self.mg.append(weight)
        self.stance.append(np.asarray(core.scheduler.stance, dtype=bool).reshape(4).copy())

    def save(self, path: str = "log.npz") -> None:
        np.savez(
            path,
            t=np.asarray(self.t),
            forces=np.asarray(self.forces),
            foot_hip=np.asarray(self.foot_hip),
            pos_z=np.asarray(self.pos_z),
            z_ref=np.asarray(self.z_ref),
            roll=np.asarray(self.roll),
            pitch=np.asarray(self.pitch),
            yaw=np.asarray(self.yaw),
            success=np.asarray(self.success, dtype=bool),
            fz_sum=np.asarray(self.fz_sum),
            mg=np.asarray(self.mg),
            stance=np.asarray(self.stance, dtype=bool),
        )
        print(f"saved {len(self.t)} samples to {path}")
