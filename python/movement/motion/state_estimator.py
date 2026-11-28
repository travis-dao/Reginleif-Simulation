"""
Python port of the Cheetah-style kinematic Kalman filter.

    x = [ p_body(3), v_body(3), p_foot_FL(3), p_foot_FR(3), p_foot_BR(3), p_foot_BL(3) ]  (world, m)

Changes for dynamic gaits:
  * accelerometer drives the predict step (if imu.accel_m_s2 is present): velocity no longer decays/drifts
    through flight and impacts, and the ballistic hack is only a fallback.
  * optional contact_hint_fn: per-foot "is loaded" confidence in [0,1] (servo load / current / impact detector)
    gates the schedule-based trust, so late touchdowns are distrusted and early ones partially trusted.
"""
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import mujoco
import numpy as np

from movement.motion.mpc import State
from movement.motion.imu import ImuData

NL = 4
NS = 6 + 3 * NL
NY = 7 * NL


def rot_from_rpy(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


@dataclass
class EstimatorConfig:
    foot_rel_body_fn: Callable[[], np.ndarray]
    swing_leg_fn: Callable[[], Sequence[int]]
    contact_hint_fn: Optional[Callable[[], np.ndarray]] = None   # -> (NL,) in [0,1]; 1 = foot clearly loaded

    gravity_z: float = -9.81

    process_pos: float = 1.0 / 20.0
    process_vel: float = 9.8 / 20.0            # used when there is NO accelerometer
    process_vel_accel: float = 1.0 / 20.0      # used when the accelerometer drives the predict step
    process_foot: float = 1.0

    meas_foot_pos: float = 0.001
    meas_foot_vel: float = 0.1
    meas_foot_height: float = 0.001

    high_suspect: float = 100.0
    touchdown_trust_s: float = 0.05
    early_touchdown_cap: float = 0.5           # max trust for a scheduled-swing foot the hint says is loaded
    foot_vel_alpha: float = 0.5

    init_var_pos: float = 1e-2
    init_var_vel: float = 1e-2
    init_var_foot: float = 1e-2


class StateEstimator:
    def __init__(self, cfg: EstimatorConfig):
        self.cfg = cfg
        self.x = np.zeros(NS)
        self.P = np.eye(NS)
        self.state = State()
        self.state.g = cfg.gravity_z
        self.initialized = False
        self.have_prev = False

        self.t_stance = np.full(NL, 1e9)
        self.trust = np.ones(NL)
        self.r_prev = np.zeros((NL, 3))
        self.dr = np.zeros((NL, 3))

    def reset(self, p0: np.ndarray, v0: np.ndarray, imu: ImuData) -> None:
        if not imu.valid:
            return
        rpy = np.asarray(imu.rpy_rad, dtype=float)
        gyro = np.asarray(imu.gyro_rad_s, dtype=float)
        R = rot_from_rpy(rpy)
        r = self._foot_rel_body()

        self.x = np.zeros(NS)
        self.x[0:3] = p0
        self.x[3:6] = v0
        for i in range(NL):
            self.x[6 + 3 * i: 9 + 3 * i] = p0 + R @ r[i]

        c = self.cfg
        diag = np.zeros(NS)
        diag[0:3] = c.init_var_pos
        diag[3:6] = c.init_var_vel
        diag[6:] = c.init_var_foot
        self.P = np.diag(diag)

        self.t_stance[:] = 1e9
        self.trust[:] = 1.0
        self.r_prev = r.copy()
        self.dr[:] = 0.0
        self.have_prev = True
        self.initialized = True
        self._publish(rpy, R, gyro)

    def _world_accel(self, imu: ImuData, R: np.ndarray) -> Optional[np.ndarray]:
        f = getattr(imu, "accel_m_s2", None)          # body-frame specific force (reads +g on z at rest)
        if f is None:
            return None
        return R @ np.asarray(f, dtype=float) + np.array([0.0, 0.0, self.cfg.gravity_z])

    def update(self, dt: float, imu: ImuData) -> State:
        if not imu.valid or dt <= 0.0:
            return self.state
        if not self.initialized:
            self.reset(np.zeros(3), np.zeros(3), imu)

        c = self.cfg
        rpy = np.asarray(imu.rpy_rad, dtype=float)
        gyro = np.asarray(imu.gyro_rad_s, dtype=float)
        R = rot_from_rpy(rpy)

        self._update_contact(dt)

        r = self._foot_rel_body()
        for i in range(NL):
            dr_raw = (r[i] - self.r_prev[i]) / dt if self.have_prev else np.zeros(3)
            self.dr[i] = c.foot_vel_alpha * dr_raw + (1.0 - c.foot_vel_alpha) * self.dr[i]
            self.r_prev[i] = r[i]
        self.have_prev = True

        # ---------------- predict ----------------
        acc = self._world_accel(imu, R)
        A = np.eye(NS)
        A[0:3, 3:6] = dt * np.eye(3)
        self.x = A @ self.x
        if acc is not None:
            self.x[0:3] += 0.5 * acc * dt * dt
            self.x[3:6] += acc * dt
        elif self.trust.max() < 0.5:
            self.x[5] += c.gravity_z * dt             # fallback: ballistic

        q_diag = np.zeros(NS)
        q_diag[0:3] = dt * c.process_pos
        q_diag[3:6] = dt * (c.process_vel_accel if acc is not None else c.process_vel)
        for i in range(NL):
            s = 1.0 + (1.0 - self.trust[i]) * c.high_suspect
            q_diag[6 + 3 * i: 9 + 3 * i] = dt * c.process_foot * s
        self.P = A @ self.P @ A.T + np.diag(q_diag)

        # ---------------- measurement ----------------
        y = np.zeros(NY)
        C = np.zeros((NY, NS))
        Rd = np.zeros(NY)

        v_pred = self.x[3:6]
        pz_pred = self.x[2]

        for i in range(NL):
            ip, iv, ih, ifoot = 3 * i, 12 + 3 * i, 24 + i, 6 + 3 * i
            trust = self.trust[i]
            scale = 1.0 + (1.0 - trust) * c.high_suspect

            p_f = R @ r[i]

            y[ip:ip + 3] = -p_f
            C[ip:ip + 3, 0:3] = np.eye(3)
            C[ip:ip + 3, ifoot:ifoot + 3] = -np.eye(3)

            dp_f = R @ (np.cross(gyro, r[i]) + self.dr[i])
            y[iv:iv + 3] = (1.0 - trust) * v_pred + trust * (-dp_f)
            C[iv:iv + 3, 3:6] = np.eye(3)

            y[ih] = (1.0 - trust) * (pz_pred + p_f[2])
            C[ih, ifoot + 2] = 1.0

            Rd[ip:ip + 3] = c.meas_foot_pos * scale
            Rd[iv:iv + 3] = c.meas_foot_vel * scale
            Rd[ih] = c.meas_foot_height * scale

        innov = y - C @ self.x
        CP = C @ self.P
        S = CP @ C.T + np.diag(Rd)
        K = np.linalg.solve(S, CP).T

        self.x = self.x + K @ innov
        self.P = (np.eye(NS) - K @ C) @ self.P
        self.P = 0.5 * (self.P + self.P.T)

        self._publish(rpy, R, gyro)
        return self.state

    def _foot_rel_body(self) -> np.ndarray:
        return np.asarray(self.cfg.foot_rel_body_fn(), dtype=float).reshape(NL, 3)

    def _update_contact(self, dt):
        c = self.cfg
        sw = c.swing_leg_fn()
        sw = {sw} if isinstance(sw, int) else set(sw)
        hint = None if c.contact_hint_fn is None else np.clip(np.asarray(c.contact_hint_fn(), float), 0.0, 1.0)
        for i in range(NL):
            h = 1.0 if hint is None else float(hint[i])
            if i in sw:
                self.t_stance[i] = 0.0
                self.trust[i] = 0.0 if hint is None else c.early_touchdown_cap * h   # early touchdown
            else:
                self.t_stance[i] += dt
                ramp = min(1.0, self.t_stance[i] / c.touchdown_trust_s) if c.touchdown_trust_s > 0 else 1.0
                self.trust[i] = ramp * h                                              # late/slipping foot

    def _publish(self, rpy: np.ndarray, R: np.ndarray, gyro: np.ndarray) -> None:
        s = self.state
        s.pos = self.x[0:3].copy()
        s.linear_vel = self.x[3:6].copy()
        s.roll, s.pitch, s.yaw = map(float, rpy)
        s.angular_vel = R @ gyro
        s.g = self.cfg.gravity_z


class MujocoFootKinematics:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, body_id: int,
                 foot_ids: Sequence[int], kind: str = "site", origin: str = "com"):
        assert len(foot_ids) == NL
        self.model, self.data, self.body_id = model, data, body_id
        self.foot_ids = list(foot_ids)
        self.kind = kind
        self.origin = origin

    def __call__(self) -> np.ndarray:
        d = self.data
        R = d.xmat[self.body_id].reshape(3, 3)
        origin = d.xipos[self.body_id] if self.origin == "com" else d.xpos[self.body_id]
        world = d.site_xpos if self.kind == "site" else d.geom_xpos
        return np.array([R.T @ (world[i] - origin) for i in self.foot_ids])