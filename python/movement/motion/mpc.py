"""Python port of the SRB convex MPC.  pip install numpy scipy osqp
 
Changes vs. previous version:
  * linearised about the REFERENCE roll/pitch/yaw (full ZYX Euler-rate map + full world inertia)
  * per-problem Q (per-gait cost weights)
  * closed-form discretisation (no expm): A is nilpotent, so the series is exact
  * AsyncMPC: solve in a worker thread, caller holds the last solution (zero-order hold)
  * fixed: horizon int, cfg=None crash
"""

import threading
import traceback
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import osqp
import scipy.sparse as sp

NX = 13  # state dimension
NU = 12  # input dimension (4 feet x 3)
NUM_LEGS = 4

IDX_THETA = 0  # roll, pitch, yaw
IDX_POS = 3
IDX_OMEGA = 6
IDX_VEL = 9
IDX_G = 12

CONSTRAINTS_PER_FOOT = 5  # 4 friction-pyramid rows + 1 normal-force row
PYRAMID_ROWS = 4
INF = 1e20


@dataclass
class State:
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    linear_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    g: float = -9.81

    def to_vector(self) -> np.ndarray:
        return np.concatenate((
            [self.roll, self.pitch, self.yaw],
            self.pos, self.angular_vel, self.linear_vel, [self.g],
        )).astype(float)

    @staticmethod
    def from_vector(x: np.ndarray) -> "State":
        return State(
            roll=float(x[0]), pitch=float(x[1]), yaw=float(x[2]),
            pos=np.array(x[IDX_POS:IDX_POS + 3], dtype=float),
            angular_vel=np.array(x[IDX_OMEGA:IDX_OMEGA + 3], dtype=float),
            linear_vel=np.array(x[IDX_VEL:IDX_VEL + 3], dtype=float),
            g=float(x[IDX_G]),
        )


@dataclass
class Input:
    """Ground reaction forces f1..f4, world frame; shape (4, 3)."""
    foot_ground_force: np.ndarray = field(default_factory=lambda: np.zeros((NUM_LEGS, 3)))

    def to_vector(self) -> np.ndarray:
        return self.foot_ground_force.reshape(-1).copy()

    @staticmethod
    def from_vector(u: np.ndarray) -> "Input":
        return Input(np.asarray(u, dtype=float).reshape(NUM_LEGS, 3).copy())


def skew(r: np.ndarray) -> np.ndarray:
    """skew(r) @ f == np.cross(r, f)"""
    return np.array([[0.0, -r[2], r[1]],
                     [r[2], 0.0, -r[0]],
                     [-r[1], r[0], 0.0]])

def rot_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp_, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp_], [0, 1, 0], [-sp_, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx

def euler_rate_map(pitch: float, yaw: float) -> np.ndarray:
    """E such that [roll_dot, pitch_dot, yaw_dot] = E @ omega_world  (ZYX). E == Rz^T when pitch == 0."""
    cp = np.cos(pitch)
    cp = cp if abs(cp) > 0.2 else np.copysign(0.2, cp)        # stay away from gimbal lock
    tp = np.sin(pitch) / cp
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([[cy / cp, sy / cp, 0.0],
                     [-sy, cy, 0.0],
                     [cy * tp, sy * tp, 1.0]])

class Model:
    """Continuous-time model: x_dot = A x + B u"""

    def __init__(self):
        self.A = np.zeros((NX, NX))
        self.B = np.zeros((NX, NU))

    def build_A(self, roll: float, pitch: float, yaw: float) -> None:
        A = self.A
        A[:] = 0.0
        A[IDX_THETA:IDX_THETA + 3, IDX_OMEGA:IDX_OMEGA + 3] = euler_rate_map(pitch, yaw)  # theta_dot = Rz^T omega
        A[IDX_POS:IDX_POS + 3, IDX_VEL:IDX_VEL + 3] = np.eye(3)              # p_dot = v
        A[IDX_VEL:IDX_VEL + 3, IDX_G] = (0.0, 0.0, 1.0)                      # v_dot += [0,0,1] g

    def build_B(self, r: np.ndarray, I_world_inv: np.ndarray, mass: float) -> None:
        """r: (4, 3) foot positions relative to CoM, world frame."""
        B = self.B
        B[:] = 0.0
        for i in range(NUM_LEGS):
            B[IDX_OMEGA:IDX_OMEGA + 3, 3 * i:3 * i + 3] = I_world_inv @ skew(r[i])
            B[IDX_VEL:IDX_VEL + 3, 3 * i:3 * i + 3] = np.eye(3) / mass

    @staticmethod
    def world_inertia_inv(I_body: np.ndarray, roll: float, pitch: float, yaw: float) -> np.ndarray:
        R = rot_zyx(roll, pitch, yaw)
        return np.linalg.inv(R @ I_body @ R.T)


@dataclass
class DiscreteModel:
    Ad: np.ndarray
    Bd: np.ndarray

    @staticmethod
    def discretize(m: Model, dt: float) -> "DiscreteModel":
        """Exact ZOH. A is nilpotent (A^3 = 0) and A^2 B = 0 (B has no g-row / A has no path out of it), so
            Ad = I + A dt + A^2 dt^2/2        Bd = B dt + A B dt^2/2
        are the full series, identical to expm of [[A, B],[0, 0]]."""
        A, B = m.A, m.B
        Ad = np.eye(NX) + A * dt + (A @ A) * (0.5 * dt * dt)
        Bd = B * dt + (A @ B) * (0.5 * dt * dt)
        return DiscreteModel(Ad=Ad, Bd=Bd)


# ----------------------------------------------------------------------------
# mpc
# ----------------------------------------------------------------------------
@dataclass
class MPCProblem:
    x0: State                           # measured current state
    x_ref: List[np.ndarray]             # N vectors (13,), desired state at steps 1..N; gravity slot == State.g
    foot_rel_pos: List[np.ndarray]      # N arrays (4, 3): foot position minus CoM, world frame
    contact: List[List[bool]]           # N lists of 4 bools: True = stance, False = swing
    Q_diag: Optional[np.array] = None   # per-gait override of cfg.Q_diag


@dataclass
class MPCResult:
    success: bool = False
    u0: Input = field(default_factory=Input)   # forces to apply now
    U: np.ndarray = field(default_factory=lambda: np.zeros(0))  # stacked solution, size 12*N
    solve_time_ms: float = 0.0


@dataclass
class MPCConfig:
    dts: np.ndarray = field(default_factory=lambda: np.array([0.02]*4 + [0.03]*4 + [0.05]*12))   # N = 20, 0.82 s total
    horizon: int = 20
    mass: float = 12.0
    I_body: np.ndarray = field(default_factory=lambda: np.eye(3))
    mu: float = 0.4
    f_min: float = 0.0
    f_max: float = 100.0
    Q_diag: np.ndarray = field(default_factory=lambda: np.ones(NX)) # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
    R_weight: float = 1e-4


class MPC:
    def __init__(self, cfg: Optional[MPCConfig] = None):
        self.cfg = cfg or MPCConfig()
        N = self.N = self.cfg.horizon
        self.dts = np.asarray(self.cfg.dts, float)
        assert len(self.dts) == N, "len(cfg.dts) must equal cfg.horizon"
        self.T = np.concatenate([[0.0], np.cumsum(self.dts)])   # length N+1

        self.models: List[DiscreteModel] = []
        self.A_qp = np.zeros((NX * N, NX))
        self.B_qp = np.zeros((NX * N, NU * N))
        self.H = np.zeros((NU * N, NU * N))
        self.q = np.zeros(NU * N)

        n_con = CONSTRAINTS_PER_FOOT * NUM_LEGS * N
        self.C = np.zeros((n_con, NU * N))
        self.lb = np.zeros(n_con)
        self.ub = np.zeros(n_con)

        mu = self.cfg.mu
        C_foot = np.array([[1, 0, -mu], [-1, 0, -mu], [0, 1, -mu], [0, -1, -mu], [0, 0, 1]], dtype=float)
        for i in range(N):
            for j in range(NUM_LEGS):
                row = CONSTRAINTS_PER_FOOT * (NUM_LEGS * i + j)
                col = NU * i + 3 * j
                self.C[row:row + CONSTRAINTS_PER_FOOT, col:col + 3] = C_foot
                self.lb[row:row + PYRAMID_ROWS] = -INF
                self.ub[row:row + PYRAMID_ROWS] = 0.0

        # constant weights
        self.K_diag = np.full(NU * N, self.cfg.R_weight)
        self.U_sol = np.zeros(NU * N)
        self.U_prev = np.zeros(NU * N)

        # W = weight, D = difference
        self.W_smooth = 1e-2
        self.prev_contact = [True] * NUM_LEGS
        self.D = np.eye(NU * N) - np.eye(NU * N, k=-NU)   # (DU)_k = u_k - u_{k-1}

        # OSQP state (one-time setup)
        self._C_sp = sp.csc_matrix(self.C)
        self._triu_idx = np.triu_indices(NU * N)  # fixed sparsity pattern for P (upper triangle)
        self._P_pattern = sp.csc_matrix(
            (np.ones(len(self._triu_idx[0])), (self._triu_idx[0], self._triu_idx[1])),
            shape=(NU * N, NU * N))
        # csc data order differs from the raw triu_indices order -> map it once
        self._P_order = self._csc_order()
        self.solver_initialized = False
        self._solver = None

    def _csc_order(self) -> np.ndarray:
        """Indices s.t. H[triu_idx][order] matches the csc data layout of the pattern."""
        n = self.N * NU
        tag = sp.csc_matrix(
            (np.arange(1, len(self._triu_idx[0]) + 1, dtype=float), (self._triu_idx[0], self._triu_idx[1])),
            shape=(n, n))
        return tag.data.astype(int) - 1  # +1/-1: keeps index 0 from being an explicit zero

    # -- 1 -------------------------------------------------------------------
    def build_discrete_models(self, p: MPCProblem) -> None:
        self.models = []
        m = Model()
        for i in range(self.N):
            roll, pitch, yaw = (float(v) for v in p.x_ref[i][:3])
            m.build_A(roll, pitch, yaw)
            m.build_B(np.asarray(p.foot_rel_pos[i]), Model.world_inertia_inv(self.cfg.I_body, roll, pitch, yaw), self.cfg.mass)
            self.models.append(DiscreteModel.discretize(m, self.dts[i]))

    # -- 2: X = A_qp x0 + B_qp U --------------------------------------------
    def build_condensed_dynamics(self) -> None:
        N = self.N
        A, B = self.A_qp, self.B_qp
        for i in range(N):
            Ad, Bd = self.models[i].Ad, self.models[i].Bd
            rs = slice(NX * i, NX * (i + 1))
            A[rs, :] = Ad if i == 0 else Ad @ A[NX * (i - 1):NX * i, :]
            B[rs, NU * i:NU * (i + 1)] = Bd
            for j in range(i):
                B[rs, NU * j:NU * (j + 1)] = Ad @ B[NX * (i - 1):NX * i, NU * j:NU * (j + 1)]

    # -- 3: min 1/2 U'HU + q'U ----------------------------------------------
    def _error(self, p: MPCProblem) -> np.ndarray:
        Y = np.concatenate([np.asarray(x, dtype=float) for x in p.x_ref])
        return self.A_qp @ p.x0.to_vector() - Y

    def build_cost(self, p: MPCProblem) -> None:
        err = self._error(p)
        Q = np.asarray(p.Q_diag if p.Q_diag is not None else self.cfg.Q_diag, float)
        Qf = Q.copy(); Qf[[5, 11]] = 0.0          # z, vz free in flight

        # scale weights by step length so the cost approximates an integral
        s = self.dts / self.dts.mean()
        L = np.concatenate([(Q if any(c) else Qf) * s[k] for k, c in enumerate(p.contact)])
        self.K_diag = np.repeat(self.cfg.R_weight * s, NU)

        BtL = self.B_qp.T * L
        self.q = 2.0 * BtL @ err
        self.H = 2.0 * BtL @ self.B_qp
        self.H[np.diag_indices_from(self.H)] += 2.0 * self.K_diag

        d0 = np.zeros(NU * self.N)
        d0[:NU] = self.U_prev[:NU]      # last applied u0 (zero if that leg was in swing)
        w = self._smooth_weights(p)
        DtW = self.D.T * w              # D' diag(w)
        self.H += 2.0 * DtW @ self.D
        self.q -= 2.0 * DtW @ d0

    def _smooth_weights(self, p):
        w = np.zeros(NU * self.N)
        for n in range(self.N):
            for j in range(NUM_LEGS):
                prev = self.prev_contact[j] if n == 0 else p.contact[n - 1][j]
                if p.contact[n][j] and prev:
                    w[NU * n + 3 * j : NU * n + 3 * j + 3] = self.W_smooth
        return w

    # -- 4: lb <= C U <= ub --------------------------------------------------
    def build_constraints(self, p: MPCProblem) -> None:
        for i in range(self.N):
            for j in range(NUM_LEGS):
                r = CONSTRAINTS_PER_FOOT * (NUM_LEGS * i + j) + PYRAMID_ROWS
                if p.contact[i][j]:
                    self.lb[r], self.ub[r] = self.cfg.f_min, self.cfg.f_max
                else:  # swing: fz pinned to 0 (pyramid then forces fx = fy = 0)
                    self.lb[r], self.ub[r] = 0.0, 0.0

    # -- 5 -------------------------------------------------------------------
    def solve_qp(self, p: MPCProblem) -> Optional[np.ndarray]:
        Px = self.H[self._triu_idx][self._P_order]
        if not self.solver_initialized:
            P = self._P_pattern.copy()
            P.data = Px
            self._solver = osqp.OSQP()
            self._solver.setup(P=P, q=self.q, A=self._C_sp, l=self.lb, u=self.ub,
                               verbose=False, warm_start=True, adaptive_rho=True,
                               eps_abs=1e-4, eps_rel=1e-4, max_iter=4000, polish=False)
            self.solver_initialized = True
        else:
            self._solver.update(Px=Px, q=self.q, l=self.lb, u=self.ub)
        self._solver.warm_start(x=self.shift(self.U_prev))

        res = self._solver.solve()
        print(res.info.status, res.info.iter, res.info.run_time*1e3, res.info.obj_val, res.info.prim_res, res.info.dual_res)
        if res.info.status not in ("Solved", "solved"):
            return None
        return np.array(res.x)

    def shift(self, U: np.ndarray) -> np.ndarray:
        """[u0 u1 ... uN-1] -> [u1 ... uN-1 uN-1]"""
        out = np.empty_like(U)
        out[:NU * (self.N - 1)] = U[NU:]
        out[NU * (self.N - 1):] = U[NU * (self.N - 1):]
        return out

    def solve(self, p: MPCProblem) -> MPCResult:
        t0 = time.perf_counter()

        self.build_discrete_models(p)
        self.build_condensed_dynamics()
        self.build_cost(p)
        self.build_constraints(p)

        sol = self.solve_qp(p)
        res = MPCResult(success=sol is not None)
        self.U_sol = sol if sol is not None else self.shift(self.U_prev)

        res.U = self.U_sol.copy()
        res.u0 = Input.from_vector(self.U_sol[:NU])
        self.U_prev = self.U_sol.copy()
        res.solve_time_ms = (time.perf_counter() - t0) * 1000.0
        self.prev_contact = list(p.contact[0])
        return res

class AsyncMPC:
    """Runs MPC.solve in a worker thread. The control loop never blocks:
    submit(problem, ctx)  -> latest-wins queue of depth 1 (a slow solve just skips stale problems)
    poll()                -> (MPCResult, ctx) once per new solution, else None
    The caller keeps applying its last solution in between (zero-order hold)."""

    def __init__(self, mpc: MPC):
        self.mpc = mpc
        self._cv = threading.Condition()
        self._job = None
        self._out = None
        self._stop = False
        self.last_error: Optional[BaseException] = None
        self._th = threading.Thread(target=self._run, name="mpc", daemon=True)
        self._th.start()

    def submit(self, problem: MPCProblem, ctx) -> None:
        with self._cv:
            self._job = (problem, ctx)
            self._cv.notify()

    def poll(self):
        with self._cv:
            out, self._out = self._out, None
            return out

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._th.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._job is not None or self._stop)
                if self._stop:
                    return
                problem, ctx = self._job
                self._job = None
            try:
                res = self.mpc.solve(problem)
            except BaseException as e:           # keep the thread alive; Core keeps the last good offsets
                self.last_error = e
                continue
            with self._cv:
                self._out = (res, ctx)