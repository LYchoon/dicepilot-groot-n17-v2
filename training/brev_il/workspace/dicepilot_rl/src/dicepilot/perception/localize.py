"""Die position and yaw from one instance mask of a fixed, calibrated camera (round 3, perception study).

A die rests flat on the mat, so its pose has three unknowns: centre (x, y) on the plane z = surface + D / 2 and the
yaw of its side faces (mod 90 deg). Two estimators:

  centroid  the mask's pixel centroid, back-projected onto the plane of the die centre. Biased in an oblique view
            (the mask also covers the side faces that look at the camera); no yaw.
  fit       the (x, y, yaw) whose projected cube silhouette (convex hull of the 8 corners) best overlaps the mask
            (IoU, local window): coarse yaw grid around the centroid start, then Nelder-Mead. Uses the known die
            size; handles perspective in any view.

Camera convention as dicepilot.perception.distractor_mask: {"R", "p", "f", "c"} with R the camera -> env rotation
of an OpenGL camera (-z forward, +y up). Pure numpy + OpenCV + SciPy (envs/vision).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import minimize

from dicepilot.perception.distractor_mask import project


def ray_plane(cam, uv, z):
    """pixel (u, v) -> the point on the horizontal plane at height z (env-local)."""
    d = np.array([(uv[0] - cam["c"][0]) / cam["f"][0], -(uv[1] - cam["c"][1]) / cam["f"][1], -1.0])
    d = cam["R"] @ d
    t = (z - cam["p"][2]) / d[2]
    return cam["p"] + t * d


def cube_corners(x, y, yaw_deg, zc, size):
    a = math.radians(yaw_deg)
    c, s, h = math.cos(a), math.sin(a), size / 2
    pts = []
    for dx in (-h, h):
        for dy in (-h, h):
            for dz in (-h, h):
                pts.append((x + c * dx - s * dy, y + s * dx + c * dy, zc + dz))
    return np.asarray(pts)


def wrap90(d):
    return (np.asarray(d, float) + 45.0) % 90.0 - 45.0


class Localizer:
    def __init__(self, size_m: float, surface_z: float):
        self.D, self.zc = size_m, surface_z + size_m / 2

    def centroid(self, mask, cam):
        v, u = np.nonzero(mask)
        p = ray_plane(cam, (u.mean(), v.mean()), self.zc)
        return float(p[0]), float(p[1])

    def _sil(self, x, y, yaw, cam, shape, off):
        uv = project(cube_corners(x, y, yaw, self.zc, self.D), cam) - off
        hull = cv2.convexHull(np.round(uv * 4).astype(np.int32))            # 2 bits of sub-pixel precision
        m = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=2)
        return m.astype(bool)

    def fit(self, mask, cam, start=None, pad=12):
        """returns (x, y, yaw_deg, iou)"""
        v, u = np.nonzero(mask)
        y0, y1 = max(0, v.min() - pad), min(mask.shape[0], v.max() + pad + 1)
        x0, x1 = max(0, u.min() - pad), min(mask.shape[1], u.max() + pad + 1)
        win = mask[y0:y1, x0:x1]
        off = np.array([x0, y0], float)
        area = win.sum()

        def iou(p):
            s = self._sil(p[0], p[1], p[2], cam, win.shape, off)
            inter = np.logical_and(s, win).sum()
            return inter / (area + s.sum() - inter + 1e-9)

        cx, cy = start if start is not None else self.centroid(mask, cam)
        best = None
        for yaw in np.arange(-45.0, 45.0, 7.5):                             # coarse: yaw grid, centroid start
            r = minimize(lambda p: -iou((p[0], p[1], yaw)), [cx, cy], method="Nelder-Mead",
                         options={"xatol": 2e-4, "fatol": 1e-4, "initial_simplex": [[cx, cy], [cx + 0.004, cy], [cx, cy + 0.004]]})
            if best is None or r.fun < best[0]:
                best = (r.fun, r.x[0], r.x[1], yaw)
        _, bx, by, byaw = best
        r = minimize(lambda p: -iou(p), [bx, by, byaw], method="Nelder-Mead",
                     options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 600,
                              "initial_simplex": [[bx, by, byaw], [bx + 0.002, by, byaw], [bx, by + 0.002, byaw], [bx, by, byaw + 4.0]]})
        x, y, yaw = r.x
        return float(x), float(y), float(wrap90(yaw)), float(-r.fun)
