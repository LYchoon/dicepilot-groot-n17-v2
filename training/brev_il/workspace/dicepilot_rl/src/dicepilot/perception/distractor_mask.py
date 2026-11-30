"""Remove the non-target dice from the side view (round 2, "mask" arm).

Per frame: SAM 3.1 finds every die ("dice" text prompt); each detection is matched to one of the dice known at the
start of the skill call (their pixel positions come from the coordinates System 2 hands over, projected with the
camera calibration); detections matched to a non-target die are painted with the colour of the mat around them.
Anything not matched (the target, a die that reappears somewhere unexpected) stays visible.
Non-target dice are matched at their start position only (they do not move unless the arm pushes them): a track that
follows its detection can be carried away by the target passing close by, which then gets painted for the rest of the
episode (first full pass, 2026-11-14: 16 of 127 demonstrations).

The same class runs offline over the demonstrations (scripts/data/mask_side_view.py) and online inside the
evaluation (dicepilot.perception.mask_server), so training and evaluation frames get identical treatment.
numpy only, apart from the segmenter that is passed in.
"""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- camera model (world-mounted cameras of the scene)
def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _quat_from_euler_xyz(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return np.array([cy * cr * cp + sy * sr * sp, cy * sr * cp - sy * cr * sp, cy * cr * sp + sy * sr * cp, sy * cr * cp - cy * sr * sp])


def _rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def camera(cam_spec: dict, dpos=(0, 0, 0), drpy_deg=(0, 0, 0)) -> dict:
    """cam_spec: one entry of scene.json["spec"]["cameras"] (pos, quat wxyz, OpenGL convention, fx, fy, cx, cy);
    dpos / drpy_deg: the per-episode mount offset, composed as lab_scene.set_camera_offset does."""
    q = _quat_mul(np.asarray(cam_spec["quat"], float), _quat_from_euler_xyz(*[math.radians(v) for v in drpy_deg]))
    return {"R": _rot(q), "p": np.asarray(cam_spec["pos"], float) + np.asarray(dpos, float),
            "f": (cam_spec["fx"], cam_spec["fy"]), "c": (cam_spec["cx"], cam_spec["cy"])}


def camera_from_T(K, T) -> dict:
    """from lab_scene.camera_info: K (3x3) and T (4x4, camera (OpenGL) -> env-local)."""
    K, T = np.asarray(K, float), np.asarray(T, float)
    return {"R": T[:3, :3], "p": T[:3, 3], "f": (K[0, 0], K[1, 1]), "c": (K[0, 2], K[1, 2])}


def project(pts, cam) -> np.ndarray:
    """world points (N, 3) -> pixels (N, 2); OpenGL camera: -z forward, +y up."""
    pc = (np.asarray(pts, float).reshape(-1, 3) - cam["p"]) @ cam["R"]
    return np.stack([cam["c"][0] + cam["f"][0] * pc[:, 0] / -pc[:, 2], cam["c"][1] - cam["f"][1] * pc[:, 1] / -pc[:, 2]], 1)


# ---------------------------------------------------------------- masks
def _dilate(m, r):
    """binary dilation with a (2r + 1) square."""
    H, W = m.shape
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] |= m[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
    return out


def half(img):
    """(2h, 2w, 3) uint8 -> (h, w, 3) by 2 x 2 averaging; the one scaling step of the masked frame path."""
    h, w, _ = img.shape
    return img.reshape(h // 2, 2, w // 2, 2, 3).astype(np.float32).mean((1, 3)).round().astype(np.uint8)


def _field(o, k):
    return o[k] if isinstance(o, dict) else getattr(o, k)


class DistractorMasker:
    def __init__(self, segmenter, prompt="dice", score=0.35, gate_px=30.0, anchor_px=12.0, dilate=3):
        """gate_px: how far the target may move between frames; anchor_px: how far a detection may be from a
        non-target die's start position to count as that die (pixels of the full-size frame)."""
        self.seg, self.prompt, self.score, self.gate, self.r = segmenter, prompt, score, gate_px, dilate
        self.anchor = anchor_px
        self.tracks = None

    def reset(self, dice_px, target: int):
        """dice_px (M, 2): pixel position of every die at the start; target: index of the die to keep."""
        self.tracks = [{"c": np.asarray(p, float), "target": k == int(target)} for k, p in enumerate(np.asarray(dice_px, float))]

    def detect(self, img):
        """[(mask (H, W) bool, centroid (x, y))] of every die SAM finds."""
        out = []
        for o in self.seg.segment_text(img, self.prompt, score_thresh=self.score):
            m = np.asarray(_field(o, "mask")).astype(bool).reshape(img.shape[:2])
            if m.any():
                ys, xs = np.nonzero(m)
                out.append((m, np.array([xs.mean(), ys.mean()])))
        return out

    def __call__(self, img):
        """img (H, W, 3) uint8 RGB -> (masked copy, paint mask (H, W) bool, info)."""
        assert self.tracks is not None, "call reset() first"
        dets = self.detect(img)
        pairs = sorted((float(np.linalg.norm(c - t["c"])), di, ti) for di, (_, c) in enumerate(dets)
                       for ti, t in enumerate(self.tracks))
        used_d, used_t, match, far = set(), set(), {}, 0.0
        for d, di, ti in pairs:
            if d > (self.gate if self.tracks[ti]["target"] else self.anchor):
                continue
            if di in used_d or ti in used_t:
                continue
            used_d.add(di); used_t.add(ti); match[di] = ti
            far = max(far, d)
        out, paint = img.copy(), np.zeros(img.shape[:2], bool)
        allm = np.zeros(img.shape[:2], bool)
        for m, _ in dets:
            allm |= m
        n_paint, target_seen = 0, False
        keep = np.zeros(img.shape[:2], bool)                 # the target's own pixels are never painted
        for di, ti in match.items():
            if self.tracks[ti]["target"]:
                keep |= dets[di][0]
        self.last_all = allm
        for di, ti in match.items():
            m, c = dets[di]
            if self.tracks[ti]["target"]:
                self.tracks[ti]["c"] = c                     # only the target is followed
                target_seen = True
                continue
            ys, xs = np.nonzero(m)
            y0, y1 = max(0, ys.min() - 3 * self.r), min(img.shape[0], ys.max() + 3 * self.r + 1)
            x0, x1 = max(0, xs.min() - 3 * self.r), min(img.shape[1], xs.max() + 3 * self.r + 1)
            sub = m[y0:y1, x0:x1]
            big = _dilate(sub, self.r)
            ring = _dilate(big, self.r) & ~big & ~allm[y0:y1, x0:x1]
            patch = out[y0:y1, x0:x1]
            fill = np.median(img[y0:y1, x0:x1][ring], 0) if ring.sum() >= 8 else np.zeros(3)
            big &= ~keep[y0:y1, x0:x1]
            patch[big] = fill.astype(np.uint8)
            paint[y0:y1, x0:x1] |= big
            n_paint += 1
        return out, paint, {"detections": len(dets), "painted": n_paint, "target_seen": target_seen,
                            "unmatched": len(dets) - len(match), "match_px": round(far, 1)}
