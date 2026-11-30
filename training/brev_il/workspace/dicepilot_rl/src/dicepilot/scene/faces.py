"""Die face logic (pure numpy). The simulated dice use spec.DiceSpec.numbering, one of spec.DIE_NUMBERINGS:
  "cw"  (scene v2, the wooden numeral dice): local +x = 1, +y = 2, -z = 3, -x = 6, -y = 5, +z = 4
  "ccw" (scene v1 and src/dice_twin, Western pip dice): the same with 3 and 4 swapped (+z = 3, -z = 4)
Opposite faces sum to 7 in both. FACE_NORMALS is the scene's table; face_normals(name) gives either one, for code
that handles real dice of both kinds. Quaternions are (w, x, y, z), world z up.

Slot names used in the dataset labels are robot-centric (env-local axes):
  top +z, bottom -z, front -x (the face towards the robot), back +x, left +y, right -y.
The side camera sits at +y, so the face it sees is "left"; the wrist camera mostly sees "top".
"""
from __future__ import annotations

import math

import numpy as np

from .spec import DIE_NUMBERINGS, DiceSpec

NUMBERING = DiceSpec.numbering
FACE_NORMALS = DIE_NUMBERINGS[NUMBERING]


def face_normals(numbering: str | None = None) -> dict:
    """{number: local normal} for a numbering name ("cw" / "ccw"); None = the scene's dice."""
    return DIE_NUMBERINGS[numbering or NUMBERING]


def numbering_from_scene(scene: dict) -> str:
    """numbering of the dice in a recorded scene dict: SceneSpec.to_dict, or a dataset's dicepilot/scene.json, which
    wraps it as {"spec": ..., "cameras": ...}. Scene v1 dumps have no "numbering" field; their dice are "ccw"."""
    scene = scene.get("spec", scene)
    if scene.get("dice", {}).get("numbering"):
        return scene["dice"]["numbering"]
    return "ccw" if scene.get("die_numbering", {}).get("+z", 3) == 3 else "cw"


# texture "up" on each face: numerals read upright when the face is seen from outside with this direction up
FACE_UP = {1: (0, 0, 1), 6: (0, 0, 1), 2: (0, 0, 1), 5: (0, 0, 1), 3: (0, 1, 0), 4: (0, 1, 0)}
SLOTS = ("top", "bottom", "front", "back", "left", "right")
SLOT_DIRS = {"top": (0, 0, 1), "bottom": (0, 0, -1), "front": (-1, 0, 0), "back": (1, 0, 0), "left": (0, 1, 0),
             "right": (0, -1, 0)}


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_axis_angle(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.r_[math.cos(ang / 2), axis * math.sin(ang / 2)]


def quat_to_mat(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_rotate(q, v):
    return quat_to_mat(q) @ np.asarray(v, float)


def quat_for_top(top: int, yaw_deg: float = 0.0, front: int | None = None) -> np.ndarray:
    """Orientation with face `top` up, then yawed about world z. `front` (optional, a side face) is turned to -y
    before the yaw."""
    n = np.asarray(FACE_NORMALS[top], float)
    z = np.array([0.0, 0.0, 1.0])
    c = float(n @ z)
    if c > 0.999:
        q = np.array([1.0, 0, 0, 0])
    elif c < -0.999:
        q = quat_axis_angle((1, 0, 0), math.pi)
    else:
        q = quat_axis_angle(np.cross(n, z), math.acos(c))
    if front is not None:
        assert front not in (top, 7 - top), "front must be a side face"
        fn = quat_rotate(q, FACE_NORMALS[front])
        q = quat_mul(quat_axis_angle(z, -math.pi / 2 - math.atan2(fn[1], fn[0])), q)
    return quat_mul(quat_axis_angle(z, math.radians(yaw_deg)), q)


def top_face(q, numbering: str | None = None) -> tuple[int, float]:
    """(number pointing up, tilt of that face normal from vertical in degrees)."""
    R = quat_to_mat(q)
    best, bz = None, -2.0
    for f, n in face_normals(numbering).items():
        zc = float(R[2] @ np.asarray(n, float))
        if zc > bz:
            best, bz = f, zc
    return best, math.degrees(math.acos(max(-1.0, min(1.0, bz))))


def yaw_of_die(q) -> float:
    """Yaw (deg, in [-45, 45)) of the side faces about world z; meaningful when a face is up."""
    R = quat_to_mat(q)
    for n in FACE_NORMALS.values():
        v = R @ np.asarray(n, float)
        if abs(v[2]) < 0.5:
            return (math.degrees(math.atan2(v[1], v[0])) + 45.0) % 90.0 - 45.0
    return 0.0


def slot_faces(q, numbering: str | None = None) -> list[int]:
    """Numbers on (top, bottom, front, back, left, right): for each slot direction the face whose normal is closest.
    Unambiguous while the die rests flat and its yaw is not near 45 deg; at exactly 45 deg front / left tie."""
    R = quat_to_mat(q)
    normals = {f: R @ np.asarray(n, float) for f, n in face_normals(numbering).items()}
    return [max(normals, key=lambda f: float(normals[f] @ np.asarray(SLOT_DIRS[s], float))) for s in SLOTS]


def footprint_xy(x, y, yaw_deg, size):
    """(4, 2) corners of a die resting flat."""
    h = size / 2
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    pts = np.array([[h, h], [-h, h], [-h, -h], [h, -h]])
    return pts @ np.array([[c, s], [-s, c]]) + np.array([x, y])
