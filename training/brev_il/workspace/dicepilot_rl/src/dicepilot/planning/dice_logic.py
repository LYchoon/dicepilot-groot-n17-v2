"""Symbolic die states and the two reorientation skills, as abstracted for the decomposition study.

A die's state is the number on each robot-centric slot (dicepilot.scene.faces.SLOTS: top, bottom, front = towards the
robot (-x), back, left (+y), right). flip and rotate permute slots, so they work for any die. Completing a state from
its top and front faces (complete / matrix / from_matrix / consistent / all_states) depends on the die's numbering:
"cw" for the wooden numeral dice, "ccw" for pip dice (dicepilot.scene.spec.DIE_NUMBERINGS); None = the scene's dice.

  flip(face)      a side face comes to the top and the old top ends at the front (towards the robot), as the
                  tilt-release expert lands it ("chosen -> top, top -> near"); the old bottom ends at the back.
                  The bottom face cannot be flipped up in one call; flipping the top is not a flip.
  rotate(ccw)     quarter turn about the vertical, + = counter-clockwise seen from above; top and bottom stay.

Positions are not modelled. FLIP_TABLE / ROT_TABLE are the same rules written out per slot; they go into the prompts
and are checked against the matrix version by check_tables().
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..scene.faces import face_normals

SLOTS = ("top", "bottom", "front", "back", "left", "right")
SIDES = ("front", "back", "left", "right")
DIRS = {"top": (0, 0, 1), "bottom": (0, 0, -1), "front": (-1, 0, 0), "back": (1, 0, 0), "left": (0, 1, 0),
        "right": (0, -1, 0)}

# new slot <- old slot, for a flip of the face currently at the given side slot
FLIP_TABLE = {
    "back": {"top": "back", "front": "top", "back": "bottom", "bottom": "front", "left": "left", "right": "right"},
    "front": {"top": "front", "front": "top", "back": "bottom", "bottom": "back", "left": "right", "right": "left"},
    "left": {"top": "left", "front": "top", "back": "bottom", "bottom": "right", "left": "front", "right": "back"},
    "right": {"top": "right", "front": "top", "back": "bottom", "bottom": "left", "left": "back", "right": "front"},
}
ROT_TABLE = {
    "counterclockwise": {"front": "left", "right": "front", "back": "right", "left": "back", "top": "top", "bottom": "bottom"},
    "clockwise": {"front": "right", "left": "front", "back": "left", "right": "back", "top": "top", "bottom": "bottom"},
}


def from_list(faces):
    """slot dict from a gt.json slot_faces list (order SLOTS)."""
    return {s: int(f) for s, f in zip(SLOTS, faces)}


def _n(f, numbering=None):
    return np.asarray(face_normals(numbering)[int(f)], float)


def matrix(s, numbering=None):
    """rotation R with R @ normal(face) = direction of the slot holding it (from top and front)."""
    t, f = _n(s["top"], numbering), _n(s["front"], numbering)
    N = np.stack([t, f, np.cross(t, f)], 1)
    D = np.stack([np.array(DIRS["top"], float), np.array(DIRS["front"], float),
                  np.cross(DIRS["top"], DIRS["front"]).astype(float)], 1)
    return D @ N.T


def from_matrix(R, numbering=None):
    normals = face_normals(numbering)
    out = {}
    for slot, d in DIRS.items():
        out[slot] = max(normals, key=lambda f: float((R @ _n(f, numbering)) @ np.asarray(d, float)))
    return out


def complete(top, front, numbering=None):
    """all six slots of a die from its top and front numbers (front must be a side face of top)."""
    if front in (top, 7 - top):
        raise ValueError(f"front {front} is not a side face of top {top}")
    return from_matrix(matrix({"top": int(top), "front": int(front)}, numbering), numbering)


def consistent(s, numbering=None):
    """True when the six numbers form a die of this numbering in some orientation."""
    try:
        return from_matrix(matrix(s, numbering), numbering) == s
    except Exception:
        return False


def slot_of(s, face):
    for k, v in s.items():
        if v == int(face):
            return k
    return None


def flip(s, face):
    """state after bringing `face` (a side face now) to the top. ValueError if it is the top or bottom face."""
    slot = slot_of(s, face)
    if slot not in SIDES:
        raise ValueError(f"face {face} is on the {slot}, not a side")
    return {new: s[old] for new, old in FLIP_TABLE[slot].items()}


def _flip_matrix(s, face, numbering=None):
    """flip worked out with rotation matrices; check_tables compares it with FLIP_TABLE."""
    f, t = _n(face, numbering), _n(s["top"], numbering)
    N = np.stack([f, t, np.cross(f, t)], 1)
    z, front = np.array([0.0, 0, 1]), np.array([-1.0, 0, 0])
    D = np.stack([z, front, np.cross(z, front)], 1)
    return from_matrix(D @ N.T, numbering)


def rotate(s, direction):
    if direction not in ROT_TABLE:
        raise ValueError(direction)
    return {new: s[old] for new, old in ROT_TABLE[direction].items()}


def check_tables(numbering=None):
    """the written-out flip table agrees with the matrix version for every orientation of both numberings (or of
    the one given)."""
    for nb in ([numbering] if numbering else ["cw", "ccw"]):
        for s in all_states(nb):
            for slot in SIDES:
                assert flip(s, s[slot]) == _flip_matrix(s, s[slot], nb), (nb, s, slot)
    return True


def all_states(numbering=None):
    """the 24 orientations of a die of this numbering."""
    return [complete(top, front, numbering) for top in range(1, 7) for front in range(1, 7)
            if front not in (top, 7 - top)]


def meets(s, goal):
    return s["top"] == goal["top"] and (goal.get("front") is None or s["front"] == goal["front"])


def plan_die(s, goal):
    """shortest list of actions [("flip", face) | ("rotate", direction)] to reach goal {"top", "front" or None};
    None if unreachable (e.g. front equal to the top or its opposite)."""
    if goal.get("top") not in range(1, 7):
        return None
    if goal.get("front") is not None and goal["front"] in (goal["top"], 7 - goal["top"]):
        return None
    key = lambda x: (x["top"], x["front"])
    q, seen = deque([(s, [])]), {key(s)}
    while q:
        cur, path = q.popleft()
        if meets(cur, goal):
            return path
        nxt = [("flip", cur[sl]) for sl in SIDES] + [("rotate", "counterclockwise"), ("rotate", "clockwise")]
        for a in nxt:
            n = flip(cur, a[1]) if a[0] == "flip" else rotate(cur, a[1])
            if key(n) not in seen:
                seen.add(key(n))
                q.append((n, path + [a]))
    return None
