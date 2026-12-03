from typing import List, Optional
from enum import Enum, auto

import numpy as np

from .leg_config import Vec3
from .leg_controller import LegController
from .gait import Gait, GAITS
from .mpc import MPC, MPCProblem, MPCResult, State, NX, NUM_LEGS
from .util import rotation_matrix_yaw
from .state_estimator import StateEstimator, EstimatorConfig, ImuData, rot_from_rpy

MM = 1e-3
def _v_m(v: Vec3) -> np.ndarray: return np.array([v.x, v.y, v.z]) * MM
def _wrap(a: float) -> float: return (a + np.pi) % (2 * np.pi) - np.pi

class Mode(Enum):
    STAND = auto()   # scheduler settled in STAND, holding position
    WALK = auto()    # walking, or a stop still in progress

class Core:
    """Forward walking only: v_cmd_mps > 0 walks straight along the held heading (yaw_des).

    No CoM shifting: the MPC tracks velocity/attitude/height and the legs place feet with
    capture-point feedback (controlled fall)."""

    def __init__(
        self,
        mpc: MPC,
        leg_ctrl: LegController,
        z_des_m: float,
        yaw_des: Optional[float] = None,
        gait: Gait = GAITS["walk"],
        solve_period_s: float = 0.03,
        ramp_s: float = 1.0,
        gravity_z_mps2: float = -9.81,
    ):
        self.mpc = mpc
        self.lc = leg_ctrl
        self.z_des = z_des_m
        self.yaw_des = yaw_des          # None -> latched to the measured yaw on the first solve
        self.period = solve_period_s
        self.ramp_s = ramp_s            # gain fades 0 -> full after engage
        self._t_engaged = 0.0

        self.gait: Gait = gait if not gait.is_stand else GAITS["walk"]   # gait used while moving
        self.lc.moving_gait = self.gait
        self._weights_gait: Optional[Gait] = None   # gait whose mpc_Q is currently loaded

        self.mode = Mode.STAND
        self._hold_xy = None

        self.v_cmd_mps = 0.0             # forward speed command, m/s (<= 0 means stand)

        # lower the height reference while a swing foot is late, so the body reaches the ground
        self.z_drop_m_s = 0.05
        self.z_drop_max_m = 0.005

        self.last_result: Optional[MPCResult] = None
        self._t_since = 1e9

        # State estimation lives in the motion subsystem: pos / linear_vel are estimated from
        # leg kinematics + the per-leg stance flags; orientation / gyro come from the IMU.
        self.estimator = StateEstimator(EstimatorConfig(
            foot_rel_body_fn=self._foot_rel_body_m,
            stance_fn=self.lc.stance_flags,
            gravity_z=gravity_z_mps2,
        ))
        self.state: State = self.estimator.state

        self._f_world = np.zeros((NUM_LEGS, 3))
        self.lc.mass_kg = mpc.cfg.mass

    # ------------------------------------------------------------------
    def set_gait(self, gait: Gait) -> None:
        """Choose the gait used while moving. Takes effect at the next cycle boundary;
        the scheduler finishes in-flight swings first."""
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

        self._t_since = 0.0
        s0 = self.state
        if self.yaw_des is None:
            self.yaw_des = s0.yaw
        self.lc.set_body_command(self.v_cmd_mps / MM)
        self.lc.set_pose_target(self.z_des)
        self._update_mode(s0)
        self._sync_mpc_weights()

        # unwrap the held heading against the measured yaw
        self.yaw_des = s0.yaw + _wrap(self.yaw_des - s0.yaw)
        x_ref = self._reference(s0)
        contact = self.lc.contact_table(self.mpc.N, self.mpc.cfg.dt)
        feet = self._foot_rel_pos(s0, x_ref, contact)

        res = self.mpc.solve(MPCProblem(x0=s0, x_ref=x_ref, foot_rel_pos=feet, contact=contact))
        self.last_result = res
        if res.success:                       # on failure keep the last good forces
            self._f_world = res.u0.foot_ground_force.copy()
        ramp = min(1.0, self._t_engaged / self.ramp_s) if self.ramp_s > 0 else 1.0
        self.lc.set_mpc_forces(self._f_world, ramp)
        return res

    # ------------------------------------------------------------------
    def _reference(self, s0: State) -> List[np.ndarray]:
        dt, N = self.mpc.cfg.dt, self.mpc.N
        v = self.lc.body_speed() * MM if self.mode is Mode.WALK else 0.0

        p = s0.pos.copy()
        if self.mode is Mode.STAND and self._hold_xy is not None:
            p[:2] = self._hold_xy

        # a late swing foot: lower the height target a little so the body falls onto it
        z_ref = self.z_des - min(self.z_drop_m_s * self.lc.max_overdue_s(), self.z_drop_max_m)

        heading = rotation_matrix_yaw(self.yaw_des)
        out = []
        for _ in range(N):
            p[:2] += heading[:2, :2] @ np.array([v, 0.0]) * dt
            p[2] = z_ref

            x = np.zeros(NX)
            x[2] = self.yaw_des
            x[3:6] = p
            x[9:12] = heading @ np.array([v, 0.0, 0.0])
            x[12] = s0.g
            out.append(x)
        return out

    def _foot_rel_pos(self, s0, x_ref, contact):
        R_full = rot_from_rpy(np.array([s0.roll, s0.pitch, s0.yaw]))
        world = [s0.pos + R_full @ _v_m(p) for p in self.lc.foot_positions_body()]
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

    def _update_mode(self, s0: State) -> None:
        if self.v_cmd_mps > 1e-3:
            self.lc.request_gait(self.gait)
            self.mode = Mode.WALK
        else:
            self.lc.request_gait(GAITS["stand"])
            if self.mode is Mode.WALK and self.lc.is_idle():
                self._hold_xy = s0.pos[:2].copy()
                self.yaw_des = s0.yaw            # latch heading too
                self.mode = Mode.STAND