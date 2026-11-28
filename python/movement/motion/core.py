from typing import List, Optional
from enum import Enum, auto

import numpy as np

from movement.leg.leg_config import Vec3
from movement.leg.gait import Gait
from movement.leg.leg_controller import LegController
from movement.motion.mpc import MPC, AsyncMPC, MPCProblem, MPCResult, State, NX, NUM_LEGS
from movement.motion.util import foot_forces_to_positions, rotation_matrix_yaw, world_vector_to_leg_frame
from movement.motion.state_estimator import StateEstimator, EstimatorConfig, ImuData

MM = 1e-3
def _v_m(v: Vec3) -> np.ndarray: return np.array([v.x, v.y, v.z]) * MM

class Mode(Enum):
    STAND = auto()
    WALK = auto() # any moving gait (walk / trot / bound ...)

class Core:
    def __init__(
        self,
        mpc: MPC,
        leg_ctrl: LegController,
        z_des_m: float,
        yaw_des: Optional[float] = None,
        solve_period_s: float = 0.02,
        gain_mm_per_n: float = 1.0,
        max_corr_mm: float = 30.0,
        ramp_s: float = 1.0,
        gravity_z_mps2: float = -9.81,
        threaded: bool = True,
        contact_hint_fn=None,
        use_gait_cost: bool = False
    ):
        self.mpc = mpc
        self.lc = leg_ctrl
        self.z_des = z_des_m
        self.yaw_des = yaw_des                  # fixed heading to hold; latched from the estimate if None
        self.period = solve_period_s
        self.gain = gain_mm_per_n
        self.max_corr = max_corr_mm
        self.ramp_s = ramp_s                    # gain fades 0 -> full after engage
        self._t_engaged = 0.0

        self.mode = Mode.STAND
        self._hold_xy = None

        self.v_cmd_mps = 0.0
        self.wz_cmd_rps = 0.0

        self._offsets: List[Vec3] = [Vec3(0.0, 0.0, 0.0) for _ in range(NUM_LEGS)]
        self._t_since = 1e9
        self.last_result: Optional[MPCResult] = None

        self._mpc_thread = AsyncMPC(mpc) if threaded else None

        # State estimation lives in the motion subsystem: pos / linear_vel are estimated from
        # leg kinematics + the gait's swing leg; orientation / gyro come from the IMU.
        self.estimator = StateEstimator(EstimatorConfig(
            foot_rel_body_fn=self._foot_rel_body_m,
            swing_leg_fn=self.lc.swing_legs,
            contact_hint_fn=contact_hint_fn,
            gravity_z=gravity_z_mps2,
        ))
        self.state: State = self.estimator.state
        self.mpc_active = False
        self.use_gait_cost = use_gait_cost

    def close(self) -> None:
        if self._mpc_thread is not None:
            self._mpc_thread.close()

    def set_gait(self, gait: Gait) -> None:
        """switch the moving gait (takes effect as the next cycle boundary)"""
        self.lc.set_walk_gait(gait)

    @property
    def z_des(self): return self._z_des
    @z_des.setter
    def z_des(self, z):
        self._z_des = z
        self.lc.body_height_m = z

    # ------------------------------------------------------------------
    def reset(self, p0: np.ndarray, v0: np.ndarray, imu: ImuData) -> None:
        self.estimator.reset(p0, v0, imu)

    def estimate(self, dt_s: float, imu: ImuData) -> State:
        self.state = self.estimator.update(dt_s, imu)
        return self.state

    def _foot_rel_body_m(self) -> np.ndarray:
        return np.array([_v_m(p) for p in self.lc.foot_positions_body_nominal()])

    # -------------------------- update --------------------------
    def step(self, dt_s: float) -> Optional[MPCResult]:
        """Call every control tick. Builds + submits a problem every solve_period; applies the newest solution as it arrives and holds it in between (zero-order hold)."""
        self._t_since += dt_s
        self._t_engaged += dt_s

        if self._t_since >= self.period:
            self._t_since = 0.0
            s0 = State.from_vector(self.state.to_vector()) # snapshot (estimator mutates in place)
            if self.yaw_des is None:
                self.yaw_des = s0.yaw
            if self.mode is Mode.WALK:
                self.yaw_des += self.wz_cmd_rps * self.period
            self.lc.set_body_command(self.v_cmd_mps / MM, self.wz_cmd_rps)
            self._update_mode(s0)

            x_ref = self._reference(s0)
            contact = self._contact_schedule()
            feet = self._foot_rel_pos(s0, x_ref, contact)
            Q = self.lc.gait.mpc_Q if self.use_gait_cost else None
            problem = MPCProblem(x0=s0, x_ref=x_ref, foot_rel_pos=feet, contact=contact, Q_diag=None if Q is None else np.asarray(Q, float))
            ctx = (s0, contact[0], s0.yaw)

            if self._mpc_thread is None:
                self._apply(self.mpc.solve(problem), ctx)
            else:
                self._mpc_thread.submit(problem, ctx)

        if self._mpc_thread is not None:
            out = self._mpc_thread.poll()
            if out is not None:
                self._apply(*out)

        if self.mode is not Mode.STAND:
            self.lc.apply_mpc_corrections(self._offsets)
        return self.last_result

    def _apply(self, res: MPCResult, ctx) -> None:
        s0, contact0, yaw = ctx
        self.last_result = res
        if res.success: # on failure keep the last good offsets
            self._offsets = self._to_offsets(s0, res.u0.foot_ground_force, contact0, yaw)

    # -------------------------- mpc --------------------------
    def _reference(self, s0: State) -> List[np.ndarray]:
        dts, N = self.mpc.dts, self.mpc.N
        moving = self.mode is Mode.WALK
        v = self.v_cmd_mps if moving else 0.0
        wz = self.wz_cmd_rps if moving else 0.0

        p = s0.pos.copy()
        if self.mode is Mode.STAND and self._hold_xy is not None:
            p[:2] = self._hold_xy

        R_des = rotation_matrix_yaw(self.yaw_des)
        v_now = float(R_des[:, 0] @ s0.linear_vel)
        a_max = 0.5 * self.mpc.cfg.mu * -s0.g
        out, vk, yawk = [], v_now, self.yaw_des
        for n in range(N):
            vk += np.clip(v - vk, -a_max * dts[n], a_max * dts[n])
            yawk += wz * dts[n]
            v_world = rotation_matrix_yaw(yawk) @ np.array([vk, 0.0, 0.0])
            p[:2] += v_world[:2] * dts[n]
            p[2] = self.z_des
            x = np.zeros(NX)
            # roll/pitch ref = 0 (level body). put a pitch ref here later if you want a deliberate pitchup.
            x[2] = yawk; x[3:6] = p; x[8] = wz; x[9:12] = v_world; x[12] = s0.g
            out.append(x)
        return out

    def _contact_schedule(self) -> List[List[bool]]:
        """straight from gait scheduler,  the same objective that drives the legs"""
        T, N = self.mpc.T, self.mpc.N
        tmid = 0.5 * (T[:-1] + T[1:])
        return [self.lc.contact_at(float(tmid[n])) for n in range(N)]

    def _foot_rel_pos(self, s0: State, x_ref, contact) -> List[np.ndarray]:
        R0 = rotation_matrix_yaw(s0.yaw)
        world = [s0.pos + R0 @ _v_m(p) for p in self.lc.foot_positions_body()]
        land_bf = [_v_m(p) for p in self.lc.landing_targets_body()]
        airborne = [not contact[0][i] for i in range(NUM_LEGS)]

        out = []
        for n in range(self.mpc.N):
            com = s0.pos if n == 0 else x_ref[n - 1][3:6]
            R = rotation_matrix_yaw(x_ref[n][2])
            r = np.zeros((NUM_LEGS, 3))
            for i in range(NUM_LEGS):
                if contact[n][i]:
                    if airborne[i]:
                        world[i] = com + R @ land_bf[i]
                        airborne[i] = False
                else:
                    airborne[i] = True
                r[i] = world[i] - com
            out.append(r)
        return out

    def _to_offsets(self, s0: State, forces: np.ndarray, contact0, yaw: float) -> List[Vec3]:
        cfg = self.mpc.cfg
        n_st = max(sum(contact0), 1)
        share = cfg.mass * -s0.g / n_st
        fw = []
        for i in range(NUM_LEGS):
            if contact0[i]:
                f = forces[i].copy()
                f[2] -= share
            else:
                f = np.zeros(3)
            fw.append(Vec3(float(f[0]), float(f[1]), float(f[2])))
        ramp = min(1.0, self._t_engaged / self.ramp_s) if self.ramp_s > 0 else 1.0
        corr_w = foot_forces_to_positions(fw, self.gain * ramp, self.max_corr)
        return [world_vector_to_leg_frame(c, yaw) for c in corr_w]

    def _update_mode(self, s0: State):
        if abs(self.v_cmd_mps) > 1e-3 or abs(self.wz_cmd_rps) > 1e-3:
            self.lc.request_start()
            self.mode = Mode.WALK
        else:
            self.lc.request_stop()
            if self.mode is Mode.WALK and self.lc.idle():
                self._hold_xy = s0.pos[:2].copy()
                self.mode = Mode.STAND