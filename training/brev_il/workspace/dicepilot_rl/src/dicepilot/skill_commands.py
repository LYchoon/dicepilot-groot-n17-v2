"""Skill-level commands: the text System 2 sends to a System 1 skill policy (pure numpy).

Three skills, one fixed sentence each. Numbers never appear: a 30 mm die is about 20 px wide in the policy's
input, so the policy cannot be asked to read digits; System 2 resolves "the die showing 4" to one die first.

  pp    "Pick up {t} and place it in the target zone."
  flip  "Flip {t} so that its {d} face comes up."      d: where that side face points now, one of 8 directions
  rot   "Turn {t} a quarter turn {r}."                 r: clockwise | counter-clockwise (seen from above)

{t} names the target by colour; when another die has the same colour a qualifier is added from the robot's
viewpoint: left / right (+y / -y) or front / back (nearer to / farther from the robot), on the axis along which
the two dice are farther apart.

Directions are robot-centric, as in the dataset's face slots: front = -x (towards the robot), back = +x,
left = +y, right = -y. Eight names (45 deg steps) keep the wanted face unique for any yaw: the named direction is
at most 22.5 deg from that face's normal and at least 67.5 deg from the next face. With four names a die yawed by
45 deg would have two equally good candidates.
"""
from __future__ import annotations

import math

import numpy as np

from .scene.faces import FACE_NORMALS, quat_rotate

SKILLS = ("pp", "flip", "rot")
SKILL_OF_OP = {"PICK_PLACE": "pp", "TR": "flip", "PP": "rot"}
TEMPLATES = {"pp": "Pick up {t} and place it in the target zone.",
             "flip": "Flip {t} so that its {d} face comes up.",
             "rot": "Turn {t} a quarter turn {r}."}
# heading of a horizontal face normal, counter-clockwise from +x in 45 deg steps
DIRS8 = ("back", "back-left", "left", "front-left", "front", "front-right", "right", "back-right")


def target_phrase(colours, pos, k):
    """(phrase, naming, qualifier, separation_m) for die k; pos (M, 3) or (M, 2) current positions.
    naming: "colour" when the colour is unique, else "colour_qualifier"."""
    same = [j for j in range(len(colours)) if j != k and colours[j] == colours[k]]
    if not same:
        return f"the {colours[k]} die", "colour", None, None
    if len(same) > 1:
        raise ValueError("more than two dice of one colour are not supported")
    j = same[0]
    dx, dy = float(pos[k][0] - pos[j][0]), float(pos[k][1] - pos[j][1])
    if abs(dy) >= abs(dx):
        q = "left" if dy > 0 else "right"
    else:
        q = "front" if dx < 0 else "back"
    return f"the {q} {colours[k]} die", "colour_qualifier", q, max(abs(dx), abs(dy))


def face_direction(quat, face: int):
    """(name, heading_deg) of the side face showing `face` on a die with orientation quat (w, x, y, z)."""
    n = quat_rotate(quat, FACE_NORMALS[int(face)])
    if abs(n[2]) > 0.5:
        raise ValueError(f"face {face} is not a side face in this pose")
    a = math.degrees(math.atan2(n[1], n[0]))
    return DIRS8[int(round(a / 45.0)) % 8], a


def face_at(quat, direction: str) -> int:
    """the number on the side face nearest to `direction` (inverse of face_direction)."""
    a = math.radians(45.0 * DIRS8.index(direction))
    d = np.array([math.cos(a), math.sin(a), 0.0])
    return max(FACE_NORMALS, key=lambda f: float(quat_rotate(quat, FACE_NORMALS[f]) @ d))


def command(skill: str, colours, pos, k, quat=None, face=None, turn_deg=None) -> dict:
    """The command for one skill call on die k in the current scene.
    flip needs quat (the die's orientation now) and face (the number to bring up); rot needs turn_deg (+ = CCW)."""
    t, naming, qual, sep = target_phrase(colours, pos, k)
    out = {"skill": skill, "target": int(k), "colour": colours[k], "naming": naming, "qualifier": qual,
           "separation_m": None if sep is None else round(sep, 4)}
    if skill == "pp":
        out["text"] = TEMPLATES["pp"].format(t=t)
    elif skill == "flip":
        d, a = face_direction(quat, face)
        out.update(face=int(face), direction=d, heading_deg=round(a, 1), text=TEMPLATES["flip"].format(t=t, d=d))
    elif skill == "rot":
        r = "counter-clockwise" if turn_deg > 0 else "clockwise"
        out.update(turn_deg=float(turn_deg), text=TEMPLATES["rot"].format(t=t, r=r))
    else:
        raise ValueError(skill)
    return out
