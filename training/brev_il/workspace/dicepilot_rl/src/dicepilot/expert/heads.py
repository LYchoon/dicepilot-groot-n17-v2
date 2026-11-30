"""Learned decision heads (docs/Learned_Decisions_Plan_v0.1.md): the runtime replacement of the IK planner's choices.
Pure numpy at runtime (the sim container loads the exported weights); trained by scripts/train/train_heads.py on the
IK teacher's labels (scripts/data/teacher_labels.py).

  H1 feasibility   P(op doable) for pick-place to a zone point / tilt-release of a side face / quarter turn
  H2 grasp heading which of the four closing-axis headings phi_k = yaw + 90 k the teacher would grasp with
                   (pick-place, quarter turn)
  H3 release roll  wrist roll (LeRobot units) at the first put_down step of a quarter turn, for a commanded grasp
  mover v4         hand-over joints (end of the 45-step approach) for a commanded grasp heading, per op type

H1 and H2 are decisions from perceived values (trained with perception noise on the inputs); H3 and the mover are
functions of the command (trained on true-pose inputs). Inputs everywhere: P (M, 3), Q (M, 4) dice poses as the
runtime has them, target index k; nothing here calls IK.
"""
from __future__ import annotations

import math
import os

import numpy as np

from ..data.units import lerobot_to_rad, rad_to_lerobot
from ..scene.faces import FACE_NORMALS, quat_axis_angle, quat_mul, quat_rotate, yaw_of_die
from .mover import decode_q, min_jerk, poly_features

N_OTHERS = 4
FAR = 0.30                      # padding for a missing other die (m)
X0, Y0 = 0.15, 0.0              # centring of the target position


def wrap(a):
    return (np.asarray(a, np.float64) + 180.0) % 360.0 - 180.0


def wrap90(a):
    return (np.asarray(a, np.float64) + 45.0) % 90.0 - 45.0


# ------------------------------------------------------------------------------------------- quantities and features
def quantities(P, Q, k):
    """per-die values the features use: x, y (M,), yaw (M,) in [-45, 45), and the world heading (deg) of every side
    face normal of die k: dict face -> heading."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    yaw = np.array([yaw_of_die(q) for q in Q])
    heads = {}
    for f, n in FACE_NORMALS.items():
        v = quat_rotate(Q[k], n)
        if abs(v[2]) < 0.5:
            heads[f] = math.degrees(math.atan2(v[1], v[0]))
    return {"x": P[:, 0].copy(), "y": P[:, 1].copy(), "yaw": yaw, "face_heading": heads}


def others_block(x, y, yaw, k):
    """(n, 4 * N_OTHERS): for the N_OTHERS dice nearest to the target, (dx, dy, sin 4 yaw, cos 4 yaw), by distance.
    x, y, yaw: (n, M) arrays; k: (n,) target index."""
    n, M = x.shape
    ar = np.arange(n)
    dx, dy = x - x[ar, k][:, None], y - y[ar, k][:, None]
    d = np.hypot(dx, dy)
    d[ar, k] = np.inf
    order = np.argsort(d, 1)[:, :min(N_OTHERS, M - 1)]
    out = np.zeros((n, 4 * N_OTHERS))
    for j in range(N_OTHERS):
        if j < order.shape[1]:
            o = order[:, j]
            ok = np.isfinite(d[ar, o])
            a = np.radians(4.0 * yaw[ar, o])
            blk = np.stack([np.where(ok, dx[ar, o], FAR), np.where(ok, dy[ar, o], FAR), np.sin(a), np.cos(a)], 1)
        else:
            blk = np.tile([FAR, FAR, 0.0, 1.0], (n, 1))
        out[:, 4 * j:4 * j + 4] = blk
    return out


def target_block(x, y, k):
    n = len(k)
    ar = np.arange(n)
    return np.stack([x[ar, k] - X0, y[ar, k] - Y0], 1)


def feat_pick(x, y, yaw, k, place):
    ar = np.arange(len(k))
    a = np.radians(4.0 * yaw[ar, k])
    return np.concatenate([target_block(x, y, k), np.stack([np.sin(a), np.cos(a)], 1), np.asarray(place) - [X0, Y0],
                           others_block(x, y, yaw, k)], 1)


def feat_tr(x, y, yaw, k, psi):
    a = np.radians(np.asarray(psi, float))
    return np.concatenate([target_block(x, y, k), np.stack([np.sin(a), np.cos(a)], 1), others_block(x, y, yaw, k)], 1)


def feat_rot(x, y, yaw, k, turn):
    ar = np.arange(len(k))
    a = np.radians(4.0 * yaw[ar, k])
    return np.concatenate([target_block(x, y, k), np.stack([np.sin(a), np.cos(a), np.sign(turn)], 1),
                           others_block(x, y, yaw, k)], 1)


def cand_phis(yaw_t):
    """(n,) target yaw -> (n, 4) candidate grasp headings yaw + 90 k, wrapped to [-180, 180)."""
    return wrap(np.asarray(yaw_t, float)[:, None] + 90.0 * np.arange(4)[None])


def feat_cand(base, phi):
    """base (n, d) op features, phi (n, 4) -> (n, 4, d + 2)."""
    a = np.radians(phi)
    return np.concatenate([np.repeat(base[:, None], 4, 1), np.sin(a)[..., None], np.cos(a)[..., None]], 2)


def motion_inputs(x, y, phi, turn=None):
    a = np.radians(np.asarray(phi, float))
    cols = [np.asarray(x, float) - X0, np.asarray(y, float) - Y0, np.sin(a), np.cos(a)]
    if turn is not None:
        cols.append(np.sign(np.broadcast_to(np.asarray(turn, float), np.shape(a))))
    return np.stack(cols, -1)


# ------------------------------------------------------------------------------------------- models
def mlp_forward(m, X):
    """m: dict with mu, sd, W0, b0, W1, b1, ... (numpy); ReLU between layers; returns the last layer's output."""
    h = (np.asarray(X, np.float64) - m["mu"]) / m["sd"]
    n = int(m["n_layers"])
    for i in range(n):
        h = h @ m[f"W{i}"] + m[f"b{i}"]
        if i < n - 1:
            h = np.maximum(h, 0.0)
    return h


def ridge_forward(m, X):
    Z = (np.atleast_2d(np.asarray(X, np.float64)) - m["mu"]) / m["sd"]
    return poly_features(Z, int(m["deg"])) @ m["W"]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


ROLL = 4


def roll_lerobot_from_deg(deg):
    q = np.zeros((np.size(deg), 6))
    q[:, ROLL] = np.radians(np.ravel(deg))
    return rad_to_lerobot(q)[:, ROLL].astype(np.float64)


def roll_deg_from_lerobot(v):
    a = np.zeros((np.size(v), 6))
    a[:, ROLL] = np.ravel(v)
    return np.degrees(lerobot_to_rad(a)[:, ROLL])


class Heads:
    """loads <dir>/heads.npz (all models, prefixed h1_pick_, h1_tr_, h1_rot_, h2_pick_, h2_rot_, h3_, mv_pick_, mv_tr_,
    mv_rot_) and answers the runtime's questions from (P, Q, k)."""

    def __init__(self, path):
        z = np.load(os.path.join(path, "heads.npz") if os.path.isdir(path) else path)
        self.m = {}
        for key in z.files:
            pre, _, name = key.partition("__")
            self.m.setdefault(pre, {})[name] = z[key]
        self.u, self.n = self.m["meta"]["u"], self.m["meta"]["n"]
        self.station = self.m["meta"]["station"]
        self.steps = int(self.m["meta"]["steps"])

    # -------------------------------------------------------------- decisions
    def _arrays(self, P, Q, k):
        q = quantities(P, Q, k)
        return q, q["x"][None], q["y"][None], q["yaw"][None], np.array([k])

    def p_op(self, P, Q, k, op):
        """H1: P(doable) of op = ("PICK_PLACE", (x, y)) | ("TR", face) | ("PP", turn_deg) on die k."""
        q, x, y, yaw, kk = self._arrays(P, Q, k)
        if op[0] == "PICK_PLACE":
            F, key = feat_pick(x, y, yaw, kk, np.asarray(op[1], float)[None]), "h1_pick"
        elif op[0] == "TR":
            if int(op[1]) not in q["face_heading"]:
                return 0.0
            F, key = feat_tr(x, y, yaw, kk, [q["face_heading"][int(op[1])]]), "h1_tr"
        else:
            F, key = feat_rot(x, y, yaw, kk, [float(op[1])]), "h1_rot"
        return float(sigmoid(mlp_forward(self.m[key], F))[0, 0])

    def grasp(self, P, Q, k, op):
        """H2 (pick-place, quarter turn) or the face table (tilt-release: face heading - 90): commanded grasp heading
        (deg) and, for H2, the four candidate probabilities."""
        q, x, y, yaw, kk = self._arrays(P, Q, k)
        if op[0] == "TR":
            return float(wrap(q["face_heading"][int(op[1])] - 90.0)), None
        if op[0] == "PICK_PLACE":
            base, key = feat_pick(x, y, yaw, kk, np.asarray(op[1], float)[None]), "h2_pick"
        else:
            base, key = feat_rot(x, y, yaw, kk, [float(op[1])]), "h2_rot"
        phi = cand_phis(yaw[0, kk])
        s = mlp_forward(self.m[key], feat_cand(base, phi).reshape(4, -1)).reshape(-1)
        p = np.exp(s - s.max())
        p /= p.sum()
        return float(phi[0, int(np.argmax(p))]), p

    def release_roll(self, x, y, phi, turn):
        """H3: LeRobot units."""
        e = ridge_forward(self.m["h3"], motion_inputs([x], [y], [phi], [turn]))
        return float(roll_lerobot_from_deg(np.degrees(np.arctan2(e[:, 0], e[:, 1])))[0])

    def handover(self, kind, x, y, phi):
        """mover v4: (6,) LeRobot units for op kind "pick" | "tr" | "rot"."""
        e = ridge_forward(self.m["mv_" + kind], motion_inputs([x], [y], [phi]))
        return rad_to_lerobot(decode_q(e))[0].astype(np.float64)

    def command(self, a_start, a_target, n):
        return a_start + (a_target - a_start) * min_jerk((n + 1) / self.steps)

    # -------------------------------------------------------------- face table: pose after an op
    def psi(self, q, f):
        m = quat_rotate(q, FACE_NORMALS[f])
        return math.degrees(math.atan2(float(m @ self.n), float(m @ self.u))) % 360.0

    def after_op(self, P, Q, k, op):
        """predicted dice poses after op on die k (geometry of the expert's ops, no IK): the die ends on the flip
        station; tilt-release turns it by -psi about z then -90 deg about n (Expert.plan_flip_round q_exp)."""
        P2, Q2 = np.array(P, float), np.array(Q, float)
        if op[0] == "PICK_PLACE":
            P2[k, :2] = op[1]
            return P2, Q2
        if op[0] == "TR":
            rho = -self.psi(Q[k], int(op[1]))
            q2 = quat_mul(quat_axis_angle([0, 0, 1], math.radians(rho)), Q[k])
            q2 = quat_mul(quat_axis_angle(self.n, -math.pi / 2), q2)
        else:
            q2 = quat_mul(quat_axis_angle([0, 0, 1], math.radians(float(op[1]))), Q[k])
        P2[k, :2] = self.station
        Q2[k] = q2 / np.linalg.norm(q2)
        return P2, Q2
