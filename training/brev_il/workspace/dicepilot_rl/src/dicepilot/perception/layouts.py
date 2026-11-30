"""Seeded random dice layouts for the D2 perception smoke test (pure numpy; used inside the sim container and on the host).

Canonical die (Western chirality, 1-2-3 counter-clockwise around their shared corner), local frame:
    +z:1  -z:6  -y:2  +y:5  +x:3  -x:4      (opposite faces sum to 7)
Numeral "up" direction (local): +y on the +z/-z faces, +z on the four side faces.
A die's world rotation is Rz(yaw) @ R24[k] (one of the 24 proper cube rotations), so every number shows up on top
with a random numeral rotation, like a rolled die. Table top is z = 0 (env-local), dice edge D = 30 mm.

Layout i: 5-8 dice, colours from {red, yellow, green, blue} with duplicates (<= 4 per colour), centres in
x 0.10-0.30 m, y -0.15..0.15 m, yaw in [-45, 45) deg; i % 5 == 3 -> one stacked pair, i % 5 == 4 -> one touching
pair; light = L0 / L1 alternating; plus a per-layout near ("wrist-like") camera pose.
"""
import itertools
import math

import numpy as np

D = 0.03
COLOURS = ("red", "yellow", "green", "blue")
FACE_NUM = {(0, 0, 1): 1, (0, 0, -1): 6, (0, -1, 0): 2, (0, 1, 0): 5, (1, 0, 0): 3, (-1, 0, 0): 4}
FACE_UP = {(0, 0, 1): (0, 1, 0), (0, 0, -1): (0, 1, 0)}  # others: (0, 0, 1)
X_RANGE, Y_RANGE = (0.10, 0.30), (-0.15, 0.15)
MIN_SEP = 0.045  # centre distance between dice that are not deliberately touching / stacked


def face_up(n):
    return FACE_UP.get(tuple(n), (0, 0, 1))


def rotations24():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for r in range(3):
                m[r, p[r]] = s[r]
            if np.linalg.det(m) > 0.5:
                out.append(m)
    return out


R24 = rotations24()
assert len(R24) == 24


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def world_faces(R):
    """number -> world normal (3,), world numeral-up (3,) for a die with rotation R."""
    return {num: (R @ np.array(n, float), R @ np.array(face_up(n), float)) for n, num in FACE_NUM.items()}


def number_facing(R, direction):
    """number on the face whose world normal is closest to `direction` (and that cosine)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    best = max(world_faces(R).items(), key=lambda kv: float(kv[1][0] @ d))
    return best[0], float(best[1][0] @ d)


def die_record(colour, xy, z, yaw, k):
    R = rot_z(yaw) @ R24[k]
    top, _ = number_facing(R, (0, 0, 1))
    front, _ = number_facing(R, (0, -1, 0))
    right, _ = number_facing(R, (1, 0, 0))
    return {"color": colour, "center": [float(xy[0]), float(xy[1]), float(z)], "yaw_deg": float(yaw), "r24": int(k),
            "R": R.round(6).tolist(), "top": top, "bottom": 7 - top, "front": front, "back": 7 - front,
            "right": right, "left": 7 - right}


def _colours(rng, n):
    while True:
        c = [COLOURS[i] for i in rng.integers(0, 4, n)]
        if max(c.count(x) for x in COLOURS) <= 4:
            return c


def _free(xy, placed, sep=MIN_SEP):
    return all(math.hypot(xy[0] - p[0], xy[1] - p[1]) >= sep for p in placed)


def _rand_xy(rng):
    return np.array([rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)])


def _inside(xy):
    return X_RANGE[0] <= xy[0] <= X_RANGE[1] and Y_RANGE[0] <= xy[1] <= Y_RANGE[1]


def make_layout(i, seed=0):
    rng = np.random.default_rng([seed, i])
    kind = "stacked" if i % 5 == 3 else "touching" if i % 5 == 4 else "plain"
    for _attempt in range(200):
        n = int(rng.integers(5, 9))
        cols = _colours(rng, n)
        dice, placed = [], []
        ok = True
        if kind == "stacked":
            xy = _rand_xy(rng)
            yaw = rng.uniform(-45, 45)
            dice.append(die_record(cols[0], xy, D / 2, yaw, int(rng.integers(24))))
            off = rng.uniform(-0.002, 0.002, 2)
            dice.append(die_record(cols[1], xy + off, 1.5 * D + 0.0002, rng.uniform(-45, 45), int(rng.integers(24))))
            dice[1]["stacked_on"] = 0
            placed += [xy]
        elif kind == "touching":
            xy = _rand_xy(rng)
            yaw = rng.uniform(-45, 45)
            for _ in range(20):
                a = math.radians(yaw + 90 * int(rng.integers(4)))
                xy2 = xy + (D + 0.001) * np.array([math.cos(a), math.sin(a)]) + rng.uniform(-0.008, 0.008) * np.array([-math.sin(a), math.cos(a)])
                if _inside(xy2):
                    break
            else:
                ok = False
            dice.append(die_record(cols[0], xy, D / 2, yaw, int(rng.integers(24))))
            dice.append(die_record(cols[1], xy2, D / 2, yaw + rng.uniform(-2, 2), int(rng.integers(24))))
            dice[1]["touching"] = 0
            placed += [xy, xy2]
        for c in cols[len(dice):]:
            for _ in range(500):
                xy = _rand_xy(rng)
                if _free(xy, placed):
                    break
            else:
                ok = False
                break
            dice.append(die_record(c, xy, D / 2, rng.uniform(-45, 45), int(rng.integers(24))))
            placed.append(xy)
        if ok:
            break
    else:
        raise RuntimeError(f"layout {i}: could not place dice")
    order = rng.permutation(len(dice))  # shuffle so the special pair is not always die 0/1
    inv = {int(o): j for j, o in enumerate(order)}
    out = []
    for j, o in enumerate(order):
        d = dict(dice[int(o)])
        for key in ("stacked_on", "touching"):
            if key in d:
                d[key] = inv[d[key]]
        d["id"] = j
        out.append(d)
    cen = np.mean([d["center"][:2] for d in out], 0)
    wrist = {"target": [float(cen[0] + rng.uniform(-0.03, 0.03)), float(cen[1] + rng.uniform(-0.03, 0.03)), 0.0],
             "az_deg": float(rng.uniform(-25, 25)), "el_deg": float(rng.uniform(50, 62)), "dist": float(rng.uniform(0.24, 0.30))}
    return {"config": i, "seed": seed, "kind": kind, "light": "L0" if i % 2 == 0 else "L1", "dice": out, "wrist": wrist}


def make_layouts(n=40, seed=0):
    return [make_layout(i, seed) for i in range(n)]


if __name__ == "__main__":
    import json
    import sys
    L = make_layouts(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
    print(json.dumps({"n": len(L), "dice": [len(x["dice"]) for x in L], "kinds": [x["kind"] for x in L]}))
    print(json.dumps(L[3], indent=1)[:1500])
