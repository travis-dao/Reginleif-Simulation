"""External disturbance helper for MuJoCo simulations.

Applies world-frame forces / torques to a body through ``data.xfrc_applied`` so you can
test the controller's stabilisation (pushes, impulses, yaw kicks, random shoves).

Notes
-----
* ``xfrc_applied`` is applied at the body's centre of mass (xipos) and *persists* between
  steps, so ``update()`` must be called every step (before ``mj_step``). It rewrites the
  value each call, which also clears it once all pushes have finished.
* Directions are 2D/3D vectors; they are normalised internally.
  frame="world"   -> vector is in the world frame
  frame="heading" -> vector is in the robot's yaw-only heading frame (x forward, y left)

Usage (python/sim/main.py)
--------------------------
    from sim.disturbance import Disturbance
    dist = Disturbance(model, data, "base_link")

    # once, e.g. when the MPC is ready:
    dist.push((1, 0), 40.0, duration=0.2)                      # 40 N forward for 0.2 s
    dist.push((0, 1), 30.0, duration=0.3, frame="heading")     # 30 N to the robot's left
    dist.impulse((-1, -1), 6.0, duration=0.05)                 # 6 N*s kick, 50 ms
    dist.twist(5.0, duration=0.2)                              # yaw torque 5 N*m
    dist.random_pushes(mag_range=(10, 40), interval=(2, 4), duration=0.15)

    # every sim step, right before mj_step:
    dist.update()

    # optional, after viewer.user_scn.ngeom = 0:
    dist.draw(viewer)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import mujoco


@dataclass
class _Event:
    t_start: float
    duration: float
    force: np.ndarray            # peak force, world frame [N]
    torque: np.ndarray           # peak torque, world frame [N*m]
    shape: str = "rect"          # "rect" | "half_sine" | "ramp"

    @property
    def t_end(self) -> float:
        return self.t_start + self.duration

    def scale(self, t: float) -> float:
        if t < self.t_start or t >= self.t_end:
            return 0.0
        u = (t - self.t_start) / max(self.duration, 1e-9)
        if self.shape == "half_sine":
            return float(np.sin(np.pi * u))
        if self.shape == "ramp":                     # linear up, then instant release
            return float(u)
        return 1.0


class Disturbance:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, body: str | int = "base_link",
                 seed: int | None = None):
        self.model = model
        self.data = data
        self.body_id = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
                        if isinstance(body, str) else int(body))
        if self.body_id < 0:
            raise ValueError(f"body '{body}' not found")

        self.events: list[_Event] = []
        self.enabled = True
        self.force = np.zeros(3)       # last applied force  (world) [N]
        self.torque = np.zeros(3)      # last applied torque (world) [N*m]

        self._rng = np.random.default_rng(seed)
        self._random_cfg: dict | None = None
        self._next_random_t = np.inf

    # ------------------------------------------------------------------ helpers
    def _to_world(self, vec, frame: str) -> np.ndarray:
        v = np.zeros(3)
        vec = np.asarray(vec, dtype=float).ravel()
        v[:len(vec)] = vec
        n = np.linalg.norm(v)
        if n < 1e-12:
            return np.zeros(3)
        v /= n
        if frame == "heading":
            R = self.data.xmat[self.body_id].reshape(3, 3)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            v = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])
        elif frame != "world":
            raise ValueError("frame must be 'world' or 'heading'")
        return v

    def _add(self, force, torque, duration, delay, shape):
        t0 = self.data.time + delay
        self.events.append(_Event(t0, float(duration), np.asarray(force, float),
                                  np.asarray(torque, float), shape))

    # --------------------------------------------------------------- public API
    def push(self, direction, magnitude: float, duration: float = 0.2, delay: float = 0.0,
             frame: str = "world", shape: str = "rect"):
        """Constant (or shaped) force of `magnitude` [N] along `direction` for `duration` [s]."""
        f = self._to_world(direction, frame) * magnitude
        self._add(f, np.zeros(3), duration, delay, shape)

    def impulse(self, direction, impulse_ns: float, duration: float = 0.05, delay: float = 0.0,
                frame: str = "world"):
        """Kick specified by impulse [N*s]: force = impulse / duration (rectangular)."""
        self.push(direction, impulse_ns / max(duration, 1e-6), duration, delay, frame, "rect")

    def twist(self, torque_nm: float, duration: float = 0.2, delay: float = 0.0,
              axis=(0, 0, 1), frame: str = "world", shape: str = "rect"):
        """Pure torque about `axis` (default yaw, +z = counter-clockwise from above)."""
        tq = self._to_world(axis, frame) * torque_nm
        self._add(np.zeros(3), tq, duration, delay, shape)

    def random_pushes(self, mag_range=(10.0, 40.0), interval=(2.0, 5.0), duration: float = 0.15,
                      frame: str = "world", planar: bool = True, shape: str = "half_sine"):
        """Start periodic random shoves (random direction/magnitude/gap). Call stop_random() to end."""
        self._random_cfg = dict(mag=mag_range, interval=interval, duration=duration,
                                frame=frame, planar=planar, shape=shape)
        self._next_random_t = self.data.time + self._rng.uniform(*interval)

    def stop_random(self):
        self._random_cfg = None
        self._next_random_t = np.inf

    def clear(self):
        """Cancel all pending/active pushes and random shoves."""
        self.events.clear()
        self.stop_random()
        self.data.xfrc_applied[self.body_id] = 0.0
        self.force[:] = 0.0
        self.torque[:] = 0.0

    @property
    def active(self) -> bool:
        return bool(np.any(self.force) or np.any(self.torque))

    # ------------------------------------------------------------------- update
    def update(self):
        """Call once per sim step before mj_step. Writes the net disturbance to xfrc_applied."""
        t = self.data.time

        if self._random_cfg is not None and t >= self._next_random_t:
            c = self._random_cfg
            ang = self._rng.uniform(0, 2 * np.pi)
            d = np.array([np.cos(ang), np.sin(ang), 0.0 if c["planar"] else self._rng.uniform(-0.3, 0.3)])
            self.push(d, self._rng.uniform(*c["mag"]), c["duration"], 0.0, c["frame"], c["shape"])
            self._next_random_t = t + c["duration"] + self._rng.uniform(*c["interval"])

        f = np.zeros(3)
        tq = np.zeros(3)
        if self.enabled:
            for e in self.events:
                s = e.scale(t)
                f += s * e.force
                tq += s * e.torque
        self.events = [e for e in self.events if e.t_end > t]    # drop finished events

        self.force, self.torque = f, tq
        self.data.xfrc_applied[self.body_id, :3] = f
        self.data.xfrc_applied[self.body_id, 3:] = tq

    # --------------------------------------------------------------------- draw
    def draw(self, viewer, scale: float = 0.01, rgba=(1.0, 0.2, 0.1, 0.9), width: float = 0.012):
        """Draw the current push as an arrow ending at the body CoM. `scale` = metres per newton."""
        fn = np.linalg.norm(self.force)
        scn = viewer.user_scn
        if fn < 1e-6 or scn.ngeom >= scn.maxgeom:
            return
        tip = self.data.xipos[self.body_id].copy()
        tail = tip - self.force * scale
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                            np.zeros(9), np.asarray(rgba, dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, width, tail, tip)
        scn.ngeom += 1