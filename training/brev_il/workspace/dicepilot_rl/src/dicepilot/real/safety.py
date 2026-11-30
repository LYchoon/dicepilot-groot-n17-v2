"""Safety layer for the real SO-ARM101 (docs/Real_Arm_Port_Plan_v0.1.md R0 item 2). Every joint target of the loop
goes through Safety.filter before the joint-offset mapping and the bus write. Works in the sim's joint units (LeRobot
-100..100 as the sim data, i.e. after dicepilot.real.env's offset correction) and the sim kinematics (dice_twin.kin).

Checks, in order, on each commanded target a (LeRobot units, (6,)):
  1. limits   joints clamped to the sim joint limits minus margin_deg (the gripper to its range)
  2. step     the change from the reference (last command; the measured pose after a stall) capped per joint at
              max_step_deg per control tick. Speed is scaled by the caller's tick period (RealBackend: hz * speed)
  3. floor    forward kinematics of the clamped target: no collision point of upper arm .. jaw below the mat top by
              more than -floor_mm. The plan said "fingertips >= 3 mm above the mat"; the expert's own grasps bring the
              jaw to 1.4 mm (measured 2026-11-24 over pick-place and tilt-release plans), so the default is
              floor_mm = -1.0 (1 mm below the mat top is refused)
  4. box      while the grip point is lower than box_z, it must stay over the mat footprint + box_margin_m (the look
              pose and home are high, outside the box)
A target that fails 3 or 4 is replaced by the reference (hold); more than max_rejects in a row raises SafetyStop.
Every event is returned to the caller for the log. The sim kinematics is only as good as the joint fit (R3): before
the fit the floor / box checks are off by up to ~1 cm.
"""
from __future__ import annotations

import dataclasses as dc

import numpy as np
import torch

from ..data.units import lerobot_to_rad, rad_to_lerobot


class SafetyStop(RuntimeError):
    pass


@dc.dataclass
class SafetyConfig:
    margin_deg: float = 3.0
    max_step_deg: tuple = (5.0, 5.0, 5.0, 6.0, 8.0, 10.0)   # per tick; peak of the look move 3.5 deg, approach ~2.5
    floor_mm: float = -1.0
    box_margin_m: float = 0.03
    box_z: float = 0.10
    max_rejects: int = 30                                   # 1 s at 30 Hz of refused targets in a row


class Safety:
    def __init__(self, spec, cfg: SafetyConfig | None = None, kin=None):
        from dice_twin.kin import So101
        self.cfg = cfg or SafetyConfig()
        self.kin = kin or So101()
        self.lim = self.kin.limits(self.cfg.margin_deg).numpy()             # (6, 2) rad
        self.lim[5] = self.kin.limits(0.0).numpy()[5]                         # gripper: full range
        self.step = np.radians(np.asarray(self.cfg.max_step_deg, float))
        self.mat_z = float(spec.mat.top_z)
        self.x_rng = (spec.mat.x_range[0] - self.cfg.box_margin_m, spec.mat.x_range[1] + self.cfg.box_margin_m)
        self.y_rng = (spec.mat.y_range[0] - self.cfg.box_margin_m, spec.mat.y_range[1] + self.cfg.box_margin_m)
        self.rejects = 0
        self.counts = {"clamp": 0, "step": 0, "floor": 0, "box": 0, "stall": 0}

    def check_pose(self, q):
        """(ok, why, min height above the mat in mm, grip point) of a joint pose q (rad, (6,))."""
        qt = torch.as_tensor(np.asarray(q, np.float64).reshape(1, 6), dtype=torch.float64)
        h, _ = self.kin.clearance(qt, table_z=self.mat_z)
        h_mm = float(h[0]) * 1e3
        g, _ = self.kin.grip_frame(qt)
        g = g[0].numpy()
        if h_mm < self.cfg.floor_mm:
            return False, "floor", h_mm, g
        if g[2] < self.cfg.box_z and not (self.x_rng[0] <= g[0] <= self.x_rng[1] and self.y_rng[0] <= g[1] <= self.y_rng[1]):
            return False, "box", h_mm, g
        return True, None, h_mm, g

    def filter(self, a_target, a_ref):
        """(a_safe, events): the target made safe, from the reference a_ref (both LeRobot units, (6,))."""
        ev = []
        q_t = lerobot_to_rad(np.asarray(a_target, np.float64))
        q_r = lerobot_to_rad(np.asarray(a_ref, np.float64))
        if not np.all(np.isfinite(q_t)):
            raise SafetyStop(f"non-finite target {a_target}")
        q = np.clip(q_t, self.lim[:, 0], self.lim[:, 1])
        if np.any(np.abs(q - q_t) > 1e-9):
            ev.append(("clamp", [int(j) for j in np.nonzero(np.abs(q - q_t) > 1e-9)[0]]))
            self.counts["clamp"] += 1
        d = q - q_r
        dc_ = np.clip(d, -self.step, self.step)
        if np.any(np.abs(dc_ - d) > 1e-9):
            ev.append(("step", round(float(np.degrees(np.abs(d - dc_)).max()), 2)))
            self.counts["step"] += 1
        q = q_r + dc_
        ok, why, h_mm, g = self.check_pose(q)
        if not ok:
            self.counts[why] += 1
            self.rejects += 1
            ev.append((why, round(h_mm, 1), [round(float(v), 3) for v in g]))
            if self.rejects > self.cfg.max_rejects:
                raise SafetyStop(f"{self.rejects} refused targets in a row (last: {why}, height {h_mm:.1f} mm, grip {g})")
            return np.asarray(a_ref, np.float32), ev
        self.rejects = 0
        return rad_to_lerobot(q).astype(np.float32), ev

    def summary(self):
        return dict(self.counts)

