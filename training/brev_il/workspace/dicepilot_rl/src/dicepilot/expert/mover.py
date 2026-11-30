"""Learned stage 1 ("mover") of the two-stage skill policies (pure numpy).

The expert's approach is one joint-space move with min-jerk timing from the command at the start of the episode to a
pre-grasp joint target (45 control steps; reproduced exactly from the demonstrations, see scripts/train/fit_mover.py).
So a mover only has to give that target: a ridge regression on polynomial features of the target die's (x, y, yaw),
fitted on the hand-over commands of the demonstrations. No image, no inverse kinematics, no collision check.

Inputs are x, y in metres (env frame) and the die yaw in degrees as dicepilot.scene.faces.yaw_of_die gives it
(in [-45, 45): the die's four side faces are equivalent). Outputs are LeRobot joint units, the datasets' action units.

Per-skill movers (2026-11-23, fallback of docs/Learned_Reach_Plan_v0.1.md section 6; scripts/train/fit_mover3.py):
the same recipe for pick-place, flip and rotate, one model per skill, saved with a "skill" entry.
  inputs   pick-place: x, y, die yaw;  flip: x, y, sin / cos of the commanded flip heading (the world heading of the
           face that comes up);  rotate: x, y, die yaw, turn sign (+1 counter-clockwise)
  outputs  shoulder pan, shoulder lift, elbow, wrist flex, gripper (rad) and sin / cos of the wrist roll (the roll
           spans about +-160 deg over the flip headings; a polynomial cannot follow it through the wrap)
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from ..data.units import lerobot_to_rad, rad_to_lerobot


def poly_features(Z, deg):
    """(n, d) standardised inputs -> (n, terms) monomials up to total degree `deg`, constant first."""
    Z = np.atleast_2d(np.asarray(Z, np.float64))
    cols = [np.ones(len(Z))]
    for dg in range(1, deg + 1):
        for c in combinations_with_replacement(range(Z.shape[1]), dg):
            cols.append(np.prod(Z[:, c], 1))
    return np.stack(cols, 1)


def inputs(x, y, yaw_deg):
    return np.stack([np.asarray(x, np.float64), np.asarray(y, np.float64), np.radians(np.asarray(yaw_deg, np.float64))], -1)


def fit(x, y, yaw_deg, actions, deg=4, lam=1e-3):
    """actions (n, 6) LeRobot units at the hand-over -> dict of arrays (what Mover loads)."""
    X = inputs(x, y, yaw_deg)
    mu, sd = X.mean(0), X.std(0)
    F = poly_features((X - mu) / sd, deg)
    W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ np.asarray(actions, np.float64))
    return {"mu": mu, "sd": sd, "deg": np.int64(deg), "lam": np.float64(lam), "W": W}


def predict(model, x, y, yaw_deg):
    Z = (inputs(x, y, yaw_deg) - model["mu"]) / model["sd"]
    return poly_features(Z, int(model["deg"])) @ model["W"]


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def inputs3(skill, x, y, yaw_deg=None, heading_deg=None, turn=None):
    """Per-skill mover inputs (n, 3 or 4)."""
    x, y = np.atleast_1d(np.asarray(x, np.float64)), np.atleast_1d(np.asarray(y, np.float64))
    if skill == "pp":
        return np.stack([x, y, np.radians(np.broadcast_to(np.asarray(yaw_deg, np.float64), x.shape))], -1)
    if skill == "flip":
        h = np.radians(np.broadcast_to(np.asarray(heading_deg, np.float64), x.shape))
        return np.stack([x, y, np.sin(h), np.cos(h)], -1)
    if skill == "rot":
        return np.stack([x, y, np.radians(np.broadcast_to(np.asarray(yaw_deg, np.float64), x.shape)),
                         np.sign(np.broadcast_to(np.asarray(turn, np.float64), x.shape))], -1)
    raise ValueError(skill)


def encode_q(q):
    """(n, 6) rad -> (n, 7): pan, lift, elbow, wrist flex, gripper, sin / cos wrist roll."""
    q = np.atleast_2d(np.asarray(q, np.float64))
    return np.concatenate([q[:, :4], q[:, 5:6], np.sin(q[:, 4:5]), np.cos(q[:, 4:5])], 1)


def decode_q(e):
    e = np.atleast_2d(e)
    return np.concatenate([e[:, :4], np.arctan2(e[:, 5:6], e[:, 6:7]), e[:, 4:5]], 1)


def fit3(skill, X, actions, deg=4, lam=1e-3):
    """X from inputs3, actions (n, 6) LeRobot units at the hand-over -> dict of arrays (what Mover loads)."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    F = poly_features((X - mu) / sd, deg)
    Y = encode_q(lerobot_to_rad(actions))
    W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Y)
    return {"mu": mu, "sd": sd, "deg": np.int64(deg), "lam": np.float64(lam), "W": W, "skill": np.str_(skill)}


def predict3(model, X):
    """(n, 6) LeRobot units."""
    Z = (np.atleast_2d(X) - model["mu"]) / model["sd"]
    return rad_to_lerobot(decode_q(poly_features(Z, int(model["deg"])) @ model["W"])).astype(np.float64)


class Mover:
    def __init__(self, path):
        z = np.load(path)
        self.model = {k: z[k] for k in ("mu", "sd", "deg", "lam", "W")}
        self.steps = int(z["steps"])
        self.skill = str(z["skill"]) if "skill" in z.files else None    # None: the 11/15 pick-place mover
        if self.skill:
            self.model["skill"] = self.skill

    def target(self, x, y, yaw_deg, heading_deg=None, turn=None):
        """(6,) LeRobot units: the joint command at the hand-over."""
        if self.skill:
            return predict3(self.model, inputs3(self.skill, x, y, yaw_deg, heading_deg, turn))[0]
        return predict(self.model, x, y, yaw_deg)[0]

    def command(self, a_start, a_target, n):
        """Command of control step n (0-based) on the way from a_start to a_target, both (6,) in the same units."""
        return a_start + (a_target - a_start) * min_jerk((n + 1) / self.steps)
