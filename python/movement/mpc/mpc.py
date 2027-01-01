"""Python port of the SRB (single rigid body) convex MPC (mpc.cpp / mpc.h / srb_model.h).

Same structure as the C++:
    buildDiscreteModels -> buildCondensedDynamics -> buildCost -> buildConstraints -> solveQP
The QP backend is OSQP (the C++ uses a cvxpygen solver; the problem is identical).

    pip install numpy scipy osqp

    python python/mpc.py
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import osqp
import scipy.sparse as sp

from ..util.const import G
from .config import StateMPCConfig

# ----------------------------------------------------------------------------
# srb_model
# ----------------------------------------------------------------------------
NX = 13  # state dimension
NU = 12  # input dimension (4 feet x 3)
NUM_LEGS = 4

# Index offsets into the 13-vector state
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
    g: float = -G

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


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def discretize(yaw: float, r: np.ndarray, I_inv_body: np.ndarray, mass: float, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretization of  x_dot = A x + B u  (r: (4, 3) foot positions relative to the CoM, world frame).
    A is nilpotent (A^3 = 0) and A^2 B = 0, so the matrix-exponential series ends after two terms:
        Ad = I + A dt + A^2 dt^2/2
        Bd = B dt + A B dt^2/2
    (Plain Euler, Ad = I + A dt, Bd = B dt, would drop the dt^2/2 terms, i.e. the force -> position path.)
    """
    Rz = rot_z(yaw)
    I_inv = Rz @ I_inv_body @ Rz.T               # inverse of the world-frame inertia

    A = np.zeros((NX, NX))
    A[IDX_THETA:IDX_THETA + 3, IDX_OMEGA:IDX_OMEGA + 3] = Rz.T    # theta_dot = Rz^T omega
    A[IDX_POS:IDX_POS + 3, IDX_VEL:IDX_VEL + 3] = np.eye(3)       # p_dot = v
    A[IDX_VEL + 2, IDX_G] = 1.0                                   # v_dot_z += g

    B = np.zeros((NX, NU))
    B[IDX_OMEGA:IDX_OMEGA + 3] = np.hstack([I_inv @ skew(r[i]) for i in range(NUM_LEGS)])
    B[IDX_VEL:IDX_VEL + 3] = np.tile(np.eye(3) / mass, NUM_LEGS)

    h2 = 0.5 * dt * dt
    return np.eye(NX) + A * dt + (A @ A) * h2, B * dt + (A @ B) * h2


# ----------------------------------------------------------------------------
# mpc
# ----------------------------------------------------------------------------
@dataclass
class MPCProblem:
    x0: State                       # measured current state
    x_ref: List[np.ndarray]         # N vectors (13,), desired state at steps 1..N; gravity slot == State.g
    foot_rel_pos: List[np.ndarray]  # N arrays (4, 3): foot position minus CoM, world frame
    contact: List[List[bool]]       # N lists of 4 bools: True = stance, False = swing


@dataclass
class MPCResult:
    success: bool = False
    u0: Input = field(default_factory=Input)   # forces to apply now
    U: np.ndarray = field(default_factory=lambda: np.zeros(0))  # stacked solution, size 12*N
    v0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v1: np.ndarray = field(default_factory=lambda: np.zeros(3))
    solve_time_ms: float = 0.0


@dataclass
class MPCConfig:
    horizon: int = 20
    dt: float = 0.03
    mass: float = 12.0
    I_body: np.ndarray = field(default_factory=lambda: np.eye(3))
    mu: float = 0.4
    f_min: float = 0.0
    f_max: float = 30.0                                             # mg * SCALE
    Q_diag: np.ndarray = field(default_factory=lambda: np.ones(NX)) # [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
    R_weight: float = 1e-6


class MPC:
    def __init__(self, cfg: Optional[MPCConfig] = None):
        self.cfg = cfg or MPCConfig()
        N = self.N = self.cfg.horizon

        self.models: List[Tuple[np.ndarray, np.ndarray]] = []   # (Ad, Bd) per horizon step
        self._I_inv_body = np.linalg.inv(self.cfg.I_body)

        self.A_qp = np.zeros((NX * N, NX))
        self.B_qp = np.zeros((NX * N, NU * N))  # upper block triangle stays zero
        self.H = np.zeros((NU * N, NU * N))
        self.q = np.zeros(NU * N)

        n_con = CONSTRAINTS_PER_FOOT * NUM_LEGS * N
        self.C = np.zeros((n_con, NU * N))
        self.lb = np.zeros(n_con)
        self.ub = np.zeros(n_con)

        mu = self.cfg.mu
        C_foot = np.array([[1, 0, -mu],
                           [-1, 0, -mu],
                           [0, 1, -mu],
                           [0, -1, -mu],
                           [0, 0, 1]], dtype=float)

        for i in range(N):
            for j in range(NUM_LEGS):
                row = CONSTRAINTS_PER_FOOT * (NUM_LEGS * i + j)
                col = NU * i + 3 * j
                self.C[row:row + CONSTRAINTS_PER_FOOT, col:col + 3] = C_foot
                self.lb[row:row + PYRAMID_ROWS] = -INF
                self.ub[row:row + PYRAMID_ROWS] = 0.0

        self.f_max = self.cfg.f_max          # active force limit; cfg.f_max stays the hardware cap (HopController reads it)
        self._applied_cfg = None
        # constant weights
        self.L_diag = np.tile(np.asarray(self.cfg.Q_diag, dtype=float), N)
        self.K_diag = np.full(NU * N, self.cfg.R_weight)

        self.U_sol = np.zeros(NU * N)
        self.U_prev = np.zeros(NU * N)

        # W = weight, D = difference
        W = 1e-3  # tune: 1e-4 .. 1e-2
        D = np.eye(NU * N) - np.eye(NU * N, k=-NU)   # (DU)_k = u_k - u_{k-1}
        self.DtWD = W * D.T @ D
        self.DtW = W * D.T

        # OSQP state (one-time setup)
        self._C_sp = sp.csc_matrix(self.C)
        # P is the dense upper triangle of H; csc stores it column by column (column j: rows 0..j),
        # which is exactly the order of H.T[tril_indices] (row j of H.T = column j of H)
        self._tri = np.tril_indices(NU * N)
        self._P_pattern = sp.csc_matrix(np.triu(np.ones((NU * N, NU * N))))
        self.solver_initialized = False
        self._solver = None

    def set_state_config(self, cfg: StateMPCConfig) -> None:
        if cfg is self._applied_cfg:         # called every tick; the D matrices below are expensive
            return
        self._applied_cfg = cfg
        self.f_max = self.cfg.f_max if cfg.f_max is None else float(cfg.f_max)

        # Q_diag weights
        self.cfg.Q_diag = cfg.Q_diag
        self.L_diag = np.tile(np.asarray(cfg.Q_diag, dtype=float), self.N)

        # R_weight, W
        n = NU * self.N
        self.cfg.R_weight = cfg.R_weight
        self.K_diag = np.full(n, cfg.R_weight)
        D = np.eye(n) - np.eye(n, k=-NU)
        self.DtWD = cfg.W * D.T @ D
        self.DtW = cfg.W * D.T

    # -- 1 -------------------------------------------------------------------
    def build_discrete_models(self, p: MPCProblem) -> None:
        cfg = self.cfg
        self.models = [discretize(float(p.x_ref[i][2]), np.asarray(p.foot_rel_pos[i]),
                                  self._I_inv_body, cfg.mass, cfg.dt) for i in range(self.N)]

    # -- 2: X = A_qp x0 + B_qp U --------------------------------------------
    def build_condensed_dynamics(self) -> None:
        A, B = self.A_qp, self.B_qp
        for i, (Ad, Bd) in enumerate(self.models):
            rs = slice(NX * i, NX * (i + 1))
            if i == 0:
                A[rs, :] = Ad
            else:
                prev = slice(NX * (i - 1), NX * i)
                A[rs, :] = Ad @ A[prev, :]
                B[rs, :NU * i] = Ad @ B[prev, :NU * i]     # all earlier input blocks at once
            B[rs, NU * i:NU * (i + 1)] = Bd

    # -- 3: min 0.5 U'HU + q'U ----------------------------------------------
    def _error(self, p: MPCProblem) -> np.ndarray:
        Y = np.concatenate([np.asarray(x, dtype=float) for x in p.x_ref])
        return self.A_qp @ p.x0.to_vector() - Y

    def build_cost(self, p: MPCProblem) -> None:
        err = self._error(p)
        # Q_diag is meant in the heading frame (x forward, y left) but the state is world frame:
        # rotate each step's position / angular velocity / velocity errors by its reference yaw before weighting
        B = self.B_qp.copy()
        for k in range(self.N):
            Rt = rot_z(float(p.x_ref[k][IDX_THETA + 2])).T
            for idx in (IDX_POS, IDX_OMEGA, IDX_VEL):
                rows = slice(NX * k + idx, NX * k + idx + 3)
                err[rows] = Rt @ err[rows]
                B[rows] = Rt @ B[rows]
        BtL = B.T * self.L_diag  # B' diag(L)
        self.q = 2.0 * BtL @ err
        self.H = 2.0 * BtL @ B
        self.H[np.diag_indices_from(self.H)] += 2.0 * self.K_diag

        d0 = np.zeros(NU * self.N)
        d0[:NU] = self.U_prev[:NU]           # last applied u0 (zero if that leg was in swing)
        self.H += 2.0 * self.DtWD
        self.q -= 2.0 * self.DtW @ d0

    # -- 4: lb <= C U <= ub --------------------------------------------------
    def build_constraints(self, p):
        m = 4                                             # taper over ~80 ms
        for j in range(NUM_LEGS):
            lift = next((k for k in range(1, self.N)
                        if p.contact[k-1][j] and not p.contact[k][j]), None)
            for i in range(self.N):
                r = CONSTRAINTS_PER_FOOT * (NUM_LEGS * i + j) + PYRAMID_ROWS
                if p.contact[i][j]:
                    ub = self.f_max
                    if lift is not None and i < lift:
                        ub *= min(1.0, (lift - i) / m)
                    self.lb[r], self.ub[r] = self.cfg.f_min, ub
                else:
                    self.lb[r], self.ub[r] = 0.0, 0.0

    # -- 5 -------------------------------------------------------------------
    def solve_qp(self, p: MPCProblem) -> Optional[np.ndarray]:
        Px = self.H.T[self._tri]
        if not self.solver_initialized:
            P = self._P_pattern.copy()
            P.data = Px
            self._solver = osqp.OSQP()
            self._solver.setup(P=P, q=self.q, A=self._C_sp, l=self.lb, u=self.ub,
                               verbose=False, warm_start=True,
                               eps_abs=1e-4, eps_rel=1e-4, max_iter=4000, polish=False)
            self.solver_initialized = True
        else:
            self._solver.update(Px=Px, q=self.q, l=self.lb, u=self.ub)
        self._solver.warm_start(x=self.shift(self.U_prev))

        res = self._solver.solve()
        if res.info.status != "Solved" and res.info.status != "solved":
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
        x0 = p.x0.to_vector()
        x1 = self.A_qp[:NX] @ x0 + self.B_qp[:NX] @ self.U_sol
        res.v0 = x0[IDX_VEL:IDX_VEL + 3].copy()
        res.v1 = x1[IDX_VEL:IDX_VEL + 3].copy()
        res.solve_time_ms = (time.perf_counter() - t0) * 1000.0
        return res