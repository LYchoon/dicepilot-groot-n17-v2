"""Learned reach (docs/Learned_Reach_Plan_v0.1.md): stage 1 of an op by a policy instead of the expert's scripted
approach. Shared by scripts/eval/eval_skill.py and scripts/eval/run_loop.py (simulator side, numpy + torch).

The scripted approach is one joint-space move of APPROACH_STEPS control steps to a pre-grasp pose 5 cm above the
grasp point. The reach policy (a unified-format Diffusion Policy: wrist camera, the 13-number state, a 32-number
condition from the command + the side frame at the reach start) is queried for exactly that many steps; then the
stage-2 policy takes over as after the scripted approach.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from dicepilot.data.units import lerobot_to_rad, rad_to_lerobot

APPROACH_STEPS = 45          # every 'approach' phase of the v2 demonstrations (582 / 582 segments)


def run_reach(env, client, cams, extra, text, n_steps=APPROACH_STEPS, on_step=None):
    """reset + condition (side frame now) + n_steps policy actions. on_step(obs, action) after each step.
    Returns (last action in LeRobot units, record)."""
    client.call_endpoint("reset", {"task": text})
    rec, a = {"steps": n_steps}, None
    ms = []
    for k in range(n_steps):
        obs = env.observe()
        if k == 0:
            rc = client.call_endpoint("condition", {"task": text, "side": np.ascontiguousarray(obs["images"]["side"][0])})
            rec["condition_ms"] = round(float(rc["ms"]), 1)
        o = {"observation.state": np.concatenate([obs["state"][0].astype(np.float32), np.asarray(extra, np.float32)]),
             "task": text}
        for c in cams:
            o[f"observation.images.{c}"] = np.ascontiguousarray(obs["images"][c][0])
        r = client.call_endpoint("get_action", {"observation": o})
        ms.append(float(r["infer_ms"]))
        a = np.asarray(r["action"], np.float32)
        env.step(a[None])
        if on_step is not None:
            on_step(obs, a, bool(r.get("new_chunk", False)))
    rec["infer_ms_mean"] = round(float(np.mean(ms)), 1)
    rec["command"] = np.round(a.astype(np.float64), 3).tolist()
    return a, rec


def _closing_heading(R):
    """angle (deg) of the gripper's closing axis (x_g, the IK's goal_x) in the table plane."""
    x = R[..., :, 0]
    return math.degrees(math.atan2(float(x[1]), float(x[0])))


def handover_diag(kin, a_reach, q_expert_rad):
    """the reach's hand-over command (LeRobot units) against the expert's (rad, (6,)): grip-point distance (mm, 3-D and
    in the table plane), closing-axis heading difference folded to [0, 90] deg (a parallel gripper is symmetric under
    180 deg) and the grasp class: same (< 20 deg), other_side (> 70 deg: the die-face pair turned by 90 deg), between."""
    q_r = torch.as_tensor(lerobot_to_rad(np.asarray(a_reach, np.float64)[None])[0], dtype=torch.float64)
    q_e = torch.as_tensor(np.asarray(q_expert_rad, np.float64).reshape(6), dtype=torch.float64)
    p_r, R_r = kin.grip_frame(q_r)
    p_e, R_e = kin.grip_frame(q_e)
    p_r, p_e = p_r.detach().cpu().numpy(), p_e.detach().cpu().numpy()
    d = (_closing_heading(R_r.detach().cpu().numpy()) - _closing_heading(R_e.detach().cpu().numpy())) % 180.0
    d = min(d, 180.0 - d)
    cls = "same" if d < 20.0 else ("other_side" if d > 70.0 else "between")
    return {"pos_mm": round(float(np.linalg.norm(p_r - p_e)) * 1e3, 2),
            "xy_mm": round(float(np.linalg.norm(p_r[:2] - p_e[:2])) * 1e3, 2),
            "dz_mm": round(float(p_r[2] - p_e[2]) * 1e3, 2),
            "heading_diff_deg": round(d, 1), "grasp": cls,
            "minus_expert": np.round(np.asarray(a_reach, np.float64) - rad_to_lerobot(q_e.numpy()[None])[0], 3).tolist()}
