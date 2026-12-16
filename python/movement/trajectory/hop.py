"""Vertical hop in place: CROUCH -> PUSH -> FLIGHT -> LAND.

Bypasses the MPC (its dt is too coarse for a ~0.1 s push and it has no flight model). Everything
is written into the shared LegCommand by apply(), after Core's normal _publish().

force = m·g·(1 + push_accel_g), push ends on leg extension, contact loss or timeout.
"""
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Tuple

import numpy as np

from ..util.const import G
from ..util.actuator_config import MAX_TORQUE


class HopPhase(IntEnum):
    CROUCH = 0
    PUSH = 1
    FLIGHT = 2
    LAND = 3
    DONE = 4


@dataclass
class HopConfig:
    crouch_m: float = 0.03            # how far the body drops before the push
    z_min_m: float = 0.08             # lowest crouch height the legs can reach (leg-limited, NOT BodyCommand.z_range)
    extension_m: float = 0.035        # extra leg travel above standing height available to the push
    handoff_s: float = 0.15           # MPC force -> static weight share at the start of the crouch
    crouch_settle_s: float = 0.25      # hold the crouch this long (and nearly still) before pushing
    crouch_timeout_s: float = 1.5
    push_max_s: float = 0.15
    flight_timeout_s: float = 0.5     # abort flight to LAND after this (also the fallback if there is no contact sensor)
    flight_blend_s: float = 0.06      # time to blend feet from takeoff pose to nominal once airborne
    flight_gain: Tuple[float, float] = (600.0, 5.0)   # (kp N/m, kd N s/m), body-frame foot PD
    min_flight_s: float = 0.05
    unload_timeout_s: float = 0.04    # feet must leave the ground within this, else abort to LAND
    land_gain_scale: Tuple[float, float] = (1.0, 6.0)  # (kp, kd) multipliers on the hold law
    land_absorb_s: float = 0.30
    att_kp: float = 20.0              # Nm/rad, roll/pitch correction during the push
    att_kd: float = 1.5               # Nm s/rad
    push_accel_g: float = 1.4         # net push acceleration in g: F_total = m g (1 + this); 1.0 -> ~2 mg
    verbose: bool = True

    push_xy_heading_n: Tuple[float, float] = (0.0, 0.0)  # total horizontal push, heading frame (x fwd, y left) [N]
    mu: float = 0.4               # keep in sync with MPCConfig.mu
    mu_margin: float = 0.7        # use at most this fraction of the friction cone



class HopController:
    def __init__(self, cfg: HopConfig = HopConfig()):
        self.cfg = cfg
        self.phase = HopPhase.DONE
        self.t = 0.0                  # time in the current phase
        self.body = None
        self.z_stand = 0.0
        self.crouch = 0.0
        self.f_total = 0.0
        self.f_foot_max = np.inf
        self._t_reached = 0.0
        self._left_ground = False
        self._foot_rel = np.zeros((4, 3))
        self.h_stand = 0.0
        self._h = 0.0
        self._vz = 0.0
        self._tau_peak, self._n_clip, self._n_push, self._tau_lim = 0.0, 0, 0, MAX_TORQUE
        self.f_h_world = np.zeros(2)
        self.tau_z = 0.0                 # NEW: feedforward yaw torque during the push [Nm]
        self._foot_latch = None
        self._t_air0 = 0.0

    @property
    def done(self) -> bool:
        return self.phase == HopPhase.DONE

    # ------------------------------------------------------------------ lifecycle
    def begin(self, body, mass_kg: float, f_foot_max: float, foot_rel: np.ndarray, 
              push_g: Optional[float] = None,  push_xy = None, yaw: float = 0.0, yaw_torque: float = 0.0) -> None:
        """push_g = net push acceleration in g (F_total = m g (1 + push_g)). None = config default."""
        c = self.cfg
        self.body = body
        self.z_stand = body.z_ref
        target = max(self.z_stand - c.crouch_m, c.z_min_m)
        self.crouch = self.z_stand - target
        if self.crouch < 0.005:
            print(f"  hop WARNING: no room to crouch (stand={self.z_stand:.3f}, floor={c.z_min_m:.3f})")
        stroke = self.crouch + c.extension_m

        self.h_stand = float(-np.mean(foot_rel[:, 2]))
        self.f_foot_max = float(f_foot_max)
        g_net = c.push_accel_g if push_g is None else float(push_g)
        f_want = mass_kg * G * (1.0 + g_net)
        self.f_total = min(f_want, 4.0 * self.f_foot_max)
        if c.verbose:
            print(f"  hop: F_total={self.f_total:.1f} N ({self.f_total / (mass_kg * G):.2f} mg), stroke={stroke:.3f} m")
            if f_want > self.f_total + 1e-6:
                print(f"  hop WARNING: asked for {f_want / (mass_kg * G):.2f} mg, capped at {self.f_total / (mass_kg * G):.2f} mg")

        body.z_cmd = target
        self._t_reached = 0.0
        self._enter(HopPhase.CROUCH)

        fxy = np.array(c.push_xy_heading_n if push_xy is None else push_xy, dtype=float)
        cy, sy = np.cos(yaw), np.sin(yaw)
        self.f_h_world = np.array([[cy, -sy], [sy, cy]]) @ fxy   # latch heading at hop start
        self.tau_z = yaw_torque

    def _enter(self, phase: HopPhase) -> None:
        if self.cfg.verbose and self.phase == HopPhase.PUSH and self._n_push:
            print(f"    push torque: peak raw {self._tau_peak:.2f} Nm (limit {self._tau_lim:.1f}), "
                  f"clipped on {self._n_clip}/{self._n_push} ticks")
        if phase == HopPhase.PUSH:
            self._tau_peak, self._n_clip, self._n_push = 0.0, 0, 0
        if self.cfg.verbose:
            print(f"  hop {self.phase.name}->{phase.name} after {self.t:.3f}s  vz={self._vz:+.2f} m/s  h={self._h:.3f} m")
        self._foot_latch = None
        self.phase = phase
        self.t = 0.0

    # ------------------------------------------------------------------ per tick (state machine)
    def update(self, dt: float, s, foot_rel: np.ndarray, contact: Optional[np.ndarray]) -> None:
        """s = State, foot_rel = (4,3) world foot minus CoM, contact = (4,) measured contact or None
        (no sensor: flight end falls back to a timer)."""
        c = self.cfg
        self.t += dt
        self._foot_rel = foot_rel
        vz = float(s.linear_vel[2])
        self._vz, self._h = vz, float(-np.mean(foot_rel[:, 2]))

        if self.phase == HopPhase.CROUCH:
            if abs(self.body.z_ref - self.body.z_cmd) < 1e-6:
                self._t_reached += dt
            ready = self._t_reached >= c.crouch_settle_s and abs(vz) < 0.05
            if ready or self.t > c.crouch_timeout_s:
                self._enter(HopPhase.PUSH)

        elif self.phase == HopPhase.PUSH:
            lost = contact is not None and self.t > 0.03 and not np.any(contact)
            extended = self._h >= self.h_stand + c.extension_m      # legs used up their stroke
            if extended or lost or self.t >= c.push_max_s:
                self.body.latch_height(self.z_stand)     # landing posture = standing pose
                self._left_ground = False
                self._enter(HopPhase.FLIGHT)

        elif self.phase == HopPhase.FLIGHT:
            
            if contact is not None:
                if not np.any(contact):
                    if not self._left_ground:
                        self._t_air0 = self.t
                    self._left_ground = True
                land = self._left_ground and bool(np.any(contact)) and self.t >= c.min_flight_s
                if not self._left_ground and self.t > c.unload_timeout_s:
                    land = True               # feet never unloaded: no hop happened, catch the body
            else:
                land = self.t >= c.flight_timeout_s
            if self.t > c.flight_timeout_s:
                land = True
            if land:
                self._enter(HopPhase.LAND)

        elif self.phase == HopPhase.LAND:
            if self.t >= c.land_absorb_s:
                self._enter(HopPhase.DONE)

    # ------------------------------------------------------------------ write LegCommand
    def apply(self, cmd, lc, s) -> None:
        """Call after Core._publish(). Overrides whatever the walk/hold publish wrote."""
        c = self.cfg
        cmd.walk_ref = None
        cmd.foot_body_des = None
        cmd.hold_gain_scale = (1.0, 1.0)
        cmd.joint_damp_scale = 1.0              # at the top, next to hold_gain_scale reset

        if self.phase == HopPhase.CROUCH:
            cmd.stance = np.ones(4, dtype=bool)
            ramp = max(0.0, 1.0 - self.t / c.handoff_s) if c.handoff_s > 0 else 0.0
            cmd.force_ramp = min(cmd.force_ramp, ramp)
            cmd.joint_damp_scale = 0.00              # or ~0.1

        elif self.phase == HopPhase.PUSH:
            cmd.stance = np.ones(4, dtype=bool)
            cmd.force_ramp = 1.0
            cmd.f_world = self._push_forces(s)
            raw = float(np.abs(lc.last_tau_raw).max())           # previous tick's torques, before the clip
            self._tau_lim = lc.tau_max_nm
            self._tau_peak = max(self._tau_peak, raw)
            self._n_clip += int(raw >= lc.tau_max_nm)
            self._n_push += 1
            cmd.hold_gain_scale = (1.0, 0.0)           # no damping against the push
            cmd.joint_damp_scale = 0.0              # or ~0.1

        elif self.phase == HopPhase.FLIGHT:
            airborne = self._left_ground
            cmd.stance = np.zeros(4, dtype=bool) if airborne else np.ones(4, dtype=bool)
            cmd.force_ramp = 0.0
            cmd.f_world = np.zeros((4, 3))

            if self._foot_latch is None:
                self._foot_latch = np.array(lc.foot_pos_body_m())    # takeoff pose, CoM-relative, body frame

            tuck = -0.005 if airborne else -c.extension_m
            nom = np.array([lc.nominal_foot_body_m(i) + np.array([0.0, 0.0, tuck]) for i in range(4)])

            if not airborne:
                des = self._foot_latch.copy()      # zero xy spring: don't fight the ground
                des[:, 2] = nom[:, 2]              # keep z extended
            else:
                a = np.clip((self.t - self._t_air0) / c.flight_blend_s, 0.0, 1.0)
                des = (1.0 - a) * self._foot_latch + a * nom

            cmd.foot_body_des = des
            cmd.foot_body_gain = c.flight_gain
            cmd.joint_damp_scale = 1.0

        elif self.phase in (HopPhase.LAND, HopPhase.DONE):
            cmd.stance = np.ones(4, dtype=bool)
            cmd.force_ramp = 0.0
            cmd.f_world = np.zeros((4, 3))
            cmd.hold_gain_scale = c.land_gain_scale
            cmd.joint_damp_scale = 1.0

    def _push_forces(self, s) -> np.ndarray:
        c = self.cfg
        r = self._foot_rel                      # moved up
        fz = np.full(4, self.f_total / 4.0)

        # horizontal share
        f = np.zeros((4, 3))
        f[:, :2] = self.f_h_world / 4.0

        # NEW: yaw torque as tangential foot forces, (r x f)_z = rx*fy - ry*fx
        if self.tau_z != 0.0:
            denom = np.sum(r[:, 0] ** 2 + r[:, 1] ** 2) + 1e-9
            f[:, 0] += -r[:, 1] * self.tau_z / denom
            f[:, 1] +=  r[:, 0] * self.tau_z / denom

        # friction cone clamp (now covers translation + yaw together)
        n = np.linalg.norm(f[:, :2], axis=1)
        f[:, :2] *= np.minimum(1.0, c.mu * c.mu_margin * fz / np.maximum(n, 1e-9))[:, None]

        # roll/pitch correction (unchanged, minus the old `r = ...` line)
        cy, sy = np.cos(s.yaw), np.sin(s.yaw)
        Rz = np.array([[cy, -sy], [sy, cy]])
        att_err = np.array([s.roll - self.body.roll_ref, s.pitch - self.body.pitch_ref])
        w_h = Rz.T @ s.angular_vel[:2]
        tau_w = Rz @ (-c.att_kp * att_err - c.att_kd * w_h)

        tau_h = np.cross(r, f).sum(axis=0)
        A = np.array([r[:, 1], -r[:, 0]])
        f[:, 2] = np.clip(fz + np.linalg.pinv(A) @ (tau_w - tau_h[:2]), 0.0, self.f_foot_max)
        return f