"""Pose tasks (Level 3): put one die in slot P with a given number on top and a given number facing the robot.
Scenario ids and the orientation reasoning labels of the Phase-2 data (docs/Pose_Scenarios_Data_Plan_v0.1.md).
Pure numpy, no Isaac.

A pose is (top, front): the numbers facing up and facing the robot (-x, faces.SLOT_DIRS). With the die's numbering
the pair fixes all six faces (planning.dice_logic.complete), so a die has 24 poses. Numbering "cw" is the wooden
numeral dice (left-handed: 1, 2, 3 go clockwise round their shared corner); "ccw" is the Western pip dice
(right-handed). Example: a "cw" die with 1 on top and 3 at the front has 2 on its right.

Scenarios (the teammate's S0-S6). S3 (several dice) is not an episode kind of its own: every kind is recorded with
1, 2, 3 or 5 dice on the mat, and the number of dice is stored with the episode.
"""
from __future__ import annotations

import math

import numpy as np

from .planning.dice_logic import SLOTS, from_list, plan_die
from .scene.faces import face_normals, quat_to_mat, slot_faces

SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5", "S6")
SCENARIO_NAMES = {
    "S0": "already correct: the die is in slot P with the goal pose, nothing to do",
    "S1": "visible face: the goal top face is visible from the side camera, the die is outside P",
    "S2": "hidden face: the goal top face is hidden from the side camera, the die is outside P",
    "S3": "several dice (not a kind of its own: the number of dice is drawn for every kind)",
    "S4": "position only: the die already has the goal pose but is outside P",
    "S5": "target absent: no die on the mat fits the description, nothing to do",
    "S6": "failure recovery: one deliberately wrong op (wrong turn, missed placement, slip or wrong flip), then the "
          "expert re-plans from the true state and finishes",
}
EPISODE_KINDS = ("S0", "S1", "S2", "S4", "S5", "S6")
# per-frame annotation.status
STATUS = ("working", "done", "target_absent")
HANDEDNESS = {"cw": "left-handed", "ccw": "right-handed"}
ERRORS = ("wrong_turn", "miss_place", "slip", "wrong_flip")
VISIBLE_MAX_DEG = 75.0      # a face counts as visible when its normal is within this angle of the view direction


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def pose_of(q, numbering=None) -> tuple[int, int]:
    """(top, front) numbers of a resting die."""
    s = slot_faces(q, numbering)
    return int(s[0]), int(s[2])


def slots_of(q, numbering=None) -> dict:
    return from_list(slot_faces(q, numbering))


def visible_faces(q, die_pos, cam_pos, max_angle_deg=VISIBLE_MAX_DEG, numbering=None) -> list[int]:
    """numbers whose face normal is within max_angle_deg of the direction from the die centre to the camera,
    most frontal first. Field of view and occlusion by other dice or the arm are not considered."""
    v = np.asarray(cam_pos, float) - np.asarray(die_pos, float)
    v = v / np.linalg.norm(v)
    R = quat_to_mat(q)
    out = []
    for f, n in face_normals(numbering).items():
        c = float((R @ np.asarray(n, float)) @ v)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, c))))
        if ang < max_angle_deg:
            out.append((ang, int(f)))
    return [f for _, f in sorted(out)]


def front_turn(q, goal_front, numbering=None) -> float:
    """counter-clockwise turn about world z (deg, [-180, 180)) that makes goal_front face the robot (-x).
    goal_front must be a side face of the resting die."""
    m = quat_to_mat(q) @ np.asarray(face_normals(numbering)[int(goal_front)], float)
    if abs(m[2]) > 0.5:
        raise ValueError(f"face {goal_front} is not a side face")
    return wrap(180.0 - math.degrees(math.atan2(m[1], m[0])))


def n_flips(top, goal_top) -> int:
    """tilt-release flips the expert needs to bring goal_top up (the -y dead zone can add a quarter turn)."""
    return 0 if goal_top == top else (2 if goal_top == 7 - top else 1)


def turn_class(deg) -> int:
    """nearest of 0, 90, 180, -90 (deg)."""
    return int(min((0, 90, 180, -90), key=lambda c: abs(wrap(deg - c))))


def in_slot(spec, pos, yaw_deg) -> dict:
    """slot-P placement checks for a resting die: centre offset (mm) and yaw from the slot axes (deg)."""
    s = spec.slot
    dx, dy = float(pos[0] - s.centre[0]), float(pos[1] - s.centre[1])
    tol = s.centre_tol(spec.dice.size)
    return {"slot_offset_mm": [round(dx * 1e3, 1), round(dy * 1e3, 1)], "slot_yaw_deg": round(float(yaw_deg), 1),
            "in_slot": bool(abs(dx) <= tol and abs(dy) <= tol), "yaw_ok": bool(abs(yaw_deg) <= s.yaw_tol_deg)}


def where(start: dict, face: int) -> str:
    for slot in SLOTS:
        if start[slot] == face:
            return slot
    raise ValueError(face)


def reasoning(start: dict, visible: list, goal: tuple, numbering: str, scenario: str, target_text: str,
              camera: str = "side") -> dict:
    """orientation reasoning label of one episode from what the camera sees at the first frame.
    start: slot dict of the target die at frame 0 (None for S5); visible: numbers visible from `camera`;
    goal: (top, front); target_text: how the instruction names the die (canonical English)."""
    gt, gf = int(goal[0]), int(goal[1])
    rec = {"numbering": numbering, "handedness": HANDEDNESS[numbering], "camera": camera, "scenario": scenario,
           "goal": {"top": gt, "front": gf}}
    if scenario == "S5" or start is None:
        rec["text"] = f"No die on the mat matches {target_text}. The target is absent, so there is nothing to do."
        return rec
    vis_slots = {where(start, f): int(f) for f in visible}
    hidden = {s: int(start[s]) for s in SLOTS if s not in vis_slots}
    adjacent = [s for s in vis_slots if s not in ("top", "bottom")]
    rec.update(start={"top": start["top"], "front": start["front"]}, slots=dict(start), visible=vis_slots,
               hidden=hidden, inferable=bool("top" in vis_slots and adjacent),
               goal_top_visible=bool(gt in vis_slots.values()), goal_top_slot=where(start, gt),
               flips=n_flips(start["top"], gt),
               symbolic_plan=[list(a) for a in (plan_die(start, {"top": gt, "front": gf}) or [])])
    seen = ", ".join(f"{n} on the {s}" if s != "top" else f"{n} on top" for s, n in vis_slots.items())
    hid = ", ".join(f"{n} on the {s}" for s, n in hidden.items())
    head = f"The {camera} camera sees {target_text}: {seen}."
    if rec["inferable"]:
        head += (f" The dice are {HANDEDNESS[numbering]}, so the hidden faces are {hid}.")
    goal_s = f"Goal: {gt} on top and {gf} facing the robot, inside slot P."
    if scenario == "S0":
        rec["text"] = f"{head} {goal_s} The die is already in slot P with this pose, so there is nothing to do."
        return rec
    slot = rec["goal_top_slot"]
    if rec["flips"] == 0:
        step = f"{gt} is already on top, so no flip is needed"
    elif rec["flips"] == 2:
        step = f"{gt} is on the bottom (hidden), so it takes two flips"
    else:
        step = f"{gt} is on the {slot} ({'visible' if rec['goal_top_visible'] else 'hidden'}), so one flip brings it up"
    if scenario == "S4":
        rec["text"] = f"{head} {goal_s} The pose is already right; only the position is wrong. Move the die into slot P."
    else:
        rec["text"] = f"{head} {goal_s} {step}; then turn the die so {gf} faces the robot and place it in slot P."
    return rec
