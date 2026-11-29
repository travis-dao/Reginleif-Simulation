from typing import List, Optional
from enum import Enum, auto

import numpy as np

from movement.leg.leg_config import Vec3
from movement.leg.leg_controller import LegController
from movement.motion.gait import Gait, GAITS
from movement.motion.mpc import MPC, MPCProblem, MPCResult, State, NX, NUM_LEGS
from movement.motion.util import foot_forces_to_positions, rotation_matrix_yaw, world_vector_to_leg_frame
from movement.motion.state_estimator import StateEstimator, EstimatorConfig, ImuData

MM = 1e-3
def _v_m(v: Vec3) -> np.ndarray: return np.array([v.x, v.y, v.z]) * MM
def _wrap(a: float) -> float: return (a + np.pi) % (2 * np.pi) - np.pi

class Mode(Enum):
    STAND = auto()   # scheduler settled in STAND, holding position
    WALK = auto()    # any moving gait, or a stop still in progress

class Core:
    def __init__(
        self,
        mpc: MPC,
        leg_ctrl: LegController,
        z_des_m: float,
        yaw_des: Optional[float] = None,
        gait: Gait = GAITS["walk"],
        solve_period_s: float = 0.03,
        gain_mm_per_n: float = 1.0,
        max_corr_mm: float = 30.0,
        ramp_s: float = 1.0,
        gravity_z_mps2: float = -9.81,
    ):
        self.mpc = mpc
        self.lc = leg_ctrl
        self.z_des = z_des_m
        self.yaw_des = yaw_des
        self.period = solve_period_s
        self.gain = gain_mm_per_n
        self.max_corr = max_corr_mm
        self.ramp_s = ramp_s            # gain fades 0 -> full after engage
        self._t_engaged = 0.0

        self.gait: Gait = gait if not gait.is_stand else GAITS["walk"]   # gait used while moving
        self.lc.moving_gait = self.gait
        self._weights_gait: Optional[Gait] = None   # gait whose mpc_Q is currently loaded

        self.mode = Mode.STAND
        self._hold_xy = None

        self.v_cmd_mps = 0.0
        self.yaw_rate_cmd = 0.0          # rad/s, + = left
        self.yaw_leash_rad = 0.3         # how far yaw_des may run ahead of the measured yaw

        self._offsets: List[Vec3] = [Vec3(0.0, 0.0, 0.0) for _ in range(NUM_LEGS)]
        self._t_since = 1e9
        self.last_result: Optional[MPCResult] = None

        # State estimation lives in the motion subsystem: pos / linear_vel are estimated from
        # leg kinematics + the per-leg stance flags; orientation / gyro come from the IMU.
        self.estimator = StateEstimator(EstimatorConfig(
            foot_rel_body_fn=self._foot_rel_body_m,
            stance_fn=self.lc.stance_flags,
            gravity_z=gravity_z_mps2,
        ))
        self.state: State = self.estimator.state

        self._v_prev = 0.0

    # ------------------------------------------------------------------
    def set_gait(self, gait: Gait) -> None:
        """Choose the gait used while moving (walk / trot / pace / bound / pronk).
        Takes effect at the next cycle boundary; the scheduler finishes in-flight swings first."""
        if gait.is_stand:
            return
        self.gait = gait
        self.lc.moving_gait = gait
        if self.mode is Mode.WALK:
            self.lc.request_gait(gait)

    def reset(self, p0: np.ndarray, v0: np.ndarray, imu: ImuData) -> None:
        """Init the estimator at a known pose (sim: spawn pose; hardware: zeros / neutral)."""
        self.estimator.reset(p0, v0, imu)

    def estimate(self, dt_s: float, imu: ImuData) -> State:
        """Estimator tick. Call EVERY control tick (also before the MPC engages), not just on
        MPC solves, so the foot velocities and contact trust stay current."""
        self.state = self.estimator.update(dt_s, imu)
        return self.state

    def _foot_rel_body_m(self) -> np.ndarray:
        """Foot positions in the body frame, (4, 3) in metres (the estimator's FK input)."""
        return np.array([_v_m(p) for p in self.lc.foot_positions_body()])

    def _sync_mpc_weights(self) -> None:
        """Load the active gait's Q (gait.mpc_Q) into the MPC when the gait changes.
        Needs MPC.set_Q(seq of NX floats); silently skipped if the MPC has no such method."""
        g = self.lc.current_gait
        if g is self._weights_gait:
            return
        self._weights_gait = g
        set_q = getattr(self.mpc, "set_Q", None)
        if set_q is not None and g.mpc_Q is not None:
            set_q(np.asarray(g.mpc_Q, dtype=float))

    # ------------------------------------------------------------------
    def step(self, dt_s: float) -> Optional[MPCResult]:
        """MPC tick; solves from the latest estimate() every solve_period."""
        self._t_since += dt_s
        self._t_engaged += dt_s
        if self._t_since < self.period:
            return self.last_result

        self._update_gait(self.v_cmd_mps, self.yaw_rate_cmd)

        elapsed = self._t_since
        self._t_since = 0.0
        s0 = self.state
        self.lc.set_body_command(self.v_cmd_mps / MM, self.yaw_rate_cmd)
        self._update_mode(s0)
        self._sync_mpc_weights()

        # unwrap yaw_des against the measured yaw and leash it
        self.yaw_des = s0.yaw + float(np.clip(_wrap(self.yaw_des - s0.yaw), -self.yaw_leash_rad, self.yaw_leash_rad))
        x_ref = self._reference(s0)
        if self.mode is Mode.WALK:
            self.yaw_des += self.lc.body_twist()[1] * elapsed
        contact = self.lc.contact_table(self.mpc.N, self.mpc.cfg.dt)
        feet = self._foot_rel_pos(s0, x_ref, contact)

        res = self.mpc.solve(MPCProblem(x0=s0, x_ref=x_ref, foot_rel_pos=feet, contact=contact))
        self.last_result = res
        if res.success:  # on failure keep the last good offsets
            # Convert forces to foot position corrections
            self._offsets = self._to_offsets(res.u0.foot_ground_force, contact[0], s0.yaw)
        self.lc.apply_mpc_corrections(self._offsets)
        return res

    # ------------------------------------------------------------------
    def _reference(self, s0: State) -> List[np.ndarray]:
        dt, N = self.mpc.cfg.dt, self.mpc.N
        if self.mode is Mode.WALK:
            v_mm, w = self.lc.body_twist()
            v = v_mm * MM
        else:
            v, w = 0.0, 0.0

        p = s0.pos.copy()
        if self.mode is Mode.STAND and self._hold_xy is not None:
            p[:2] = self._hold_xy

        out = []
        for k in range(N):
            yaw_mid = self.yaw_des + w * (k + 0.5) * dt     # midpoint integration of the arc
            yaw_end = self.yaw_des + w * (k + 1) * dt
            p[:2] += rotation_matrix_yaw(yaw_mid)[:2, :2] @ np.array([v, 0.0]) * dt
            p[2] = self.z_des

            x = np.zeros(NX)
            x[2] = yaw_end
            x[3:6] = p
            x[8] = w                                        # yaw rate
            x[9:12] = rotation_matrix_yaw(yaw_end) @ np.array([v, 0.0, 0.0])
            x[12] = s0.g
            out.append(x)
        return out

    def _foot_rel_pos(self, s0: State, x_ref, contact) -> List[np.ndarray]:
        """Foot minus CoM, world frame, metres, per step.
        Planted feet are fixed in the WORLD (so r shrinks/grows as the CoM advances);
        a foot that lands inside the horizon is planted at its nominal touchdown point."""
        R0 = rotation_matrix_yaw(s0.yaw)
        world = [s0.pos + R0 @ _v_m(p) for p in self.lc.foot_positions_body()]
        land_bf = [_v_m(p) for p in self.lc.landing_targets_body()]
        airborne = [not contact[0][i] for i in range(NUM_LEGS)]

        out = []
        for k in range(self.mpc.N):
            com = s0.pos if k == 0 else x_ref[k - 1][3:6]   # CoM at the START of step k
            R = rotation_matrix_yaw(x_ref[k][2])
            r = np.zeros((NUM_LEGS, 3))
            for i in range(NUM_LEGS):
                if contact[k][i]:
                    if airborne[i]:                          # touchdown
                        world[i] = com + R @ land_bf[i]
                        airborne[i] = False
                else:
                    airborne[i] = True
                r[i] = world[i] - com
            out.append(r)
        return out

    def _to_offsets(self, forces: np.ndarray, contact0, yaw: float) -> List[Vec3]:
        """MPC forces -> leg-frame foot offsets (mm).
        The kinematic standing pose already carries the static load, so only the
        deviation from an even weight share is turned into an offset."""
        cfg = self.mpc.cfg
        n_st = max(sum(contact0), 1)
        share = cfg.mass * 9.81 / n_st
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

    def _foot_positions_world(self, s0: State) -> np.ndarray:
        """Return FL, FR, BR, BL foot positions in world coordinates (m)."""
        R = rotation_matrix_yaw(s0.yaw)
        feet_body = self.lc.foot_positions_body()

        return np.array([
            s0.pos + R @ _v_m(foot)
            for foot in feet_body
        ], dtype=float)

    def _update_mode(self, s0):
        moving = abs(self.v_cmd_mps) > 1e-3 or abs(self.yaw_rate_cmd) > 1e-3
        if moving:
            self.lc.request_gait(self.gait)
            self.mode = Mode.WALK
        else:
            self.lc.request_gait(GAITS["stand"])
            if self.mode is Mode.WALK and self.lc.is_idle():
                self._hold_xy = s0.pos[:2].copy()
                self.yaw_des = s0.yaw            # latch heading too
                self.mode = Mode.STAND

    def _update_gait(self, cmd_v_mps: float, cmd_yaw_rate: float) -> None:
        if abs(cmd_v_mps) > 1e-3:
            self.set_gait(GAITS["walk"] if cmd_v_mps > 0.0 else GAITS["walk_b"])
        if abs(cmd_v_mps) < 1e-3 and abs(cmd_yaw_rate) > 1e-3:
            self.set_gait(GAITS["turn_r"] if cmd_yaw_rate < 0.0 else GAITS["turn_l"])