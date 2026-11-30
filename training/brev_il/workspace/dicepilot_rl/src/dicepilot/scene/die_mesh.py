"""Geometry of the scene v2 die (pure numpy; scipy only for the collision hull's triangles).

The purchased wooden dice are a cube of edge a intersected with a concentric sphere of radius R (a/2 < R < a/sqrt(2)):
each face keeps a flat disc of radius rho = sqrt(R^2 - (a/2)^2), and everything between the discs is sphere. With the
measured a = 29 mm and a 25.5 mm flat disc, R = 19.3 mm (photos 2026-11-20).

visual_mesh()      triangles for rendering: per face a polar disc plus the sphere zone up to the cube edges, with a
                   crisp crease (separate disc / sphere normals) and UVs into a 3 x 2 texture atlas (ATLAS)
collision_points() a few hundred surface points; their convex hull is the PhysX collider
mass_factors()     volume and inertia of the solid, for set_die_physics

The face mesh is built once in the face's gnomonic coordinates (u, v) = (x/z, y/z) for the +z face, where the cube
face is the square [-1, 1]^2 and the flat disc is the circle of radius tan(theta) = rho / (a/2), then rotated onto
each numbered face, so neighbouring faces share their edge points exactly.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

# texture atlas: number -> (column, row from the top) in a 3 x 2 grid of square tiles
ATLAS = {1: (0, 0), 2: (1, 0), 3: (2, 0), 4: (0, 1), 5: (1, 1), 6: (2, 1)}
ATLAS_COLS, ATLAS_ROWS = 3, 2


def flat_radius(size, radius):
    """radius of the flat disc on each face."""
    return math.sqrt(radius ** 2 - (size / 2) ** 2)


def _square_perimeter(m):
    """4m points on the boundary of [-1, 1]^2, counter-clockwise from the corner (1, -1)."""
    k = np.arange(m) * 2.0 / m
    return np.concatenate([np.stack([np.ones(m), -1 + k], 1), np.stack([1 - k, np.ones(m)], 1),
                           np.stack([-np.ones(m), 1 - k], 1), np.stack([-1 + k, -np.ones(m)], 1)])


def _canonical_face(size, radius, n_disc, n_sphere, m_edge):
    """mesh of the +z face region: points, normals, triangles (local frame, z = face normal)."""
    h = size / 2
    r0 = flat_radius(size, radius) / h               # disc radius in gnomonic units
    b = _square_perimeter(m_edge)                    # (P, 2)
    phi = np.arctan2(b[:, 1], b[:, 0])
    c = r0 * np.stack([np.cos(phi), np.sin(phi)], 1)
    P = len(b)
    pts, nrm, tris = [], [], []

    def ring_index(start, i, j):
        return start + i * P + (j % P)

    # flat disc: centre + n_disc rings out to the crease, all with the face normal
    pts.append(np.array([[0.0, 0.0, h]]))
    for i in range(1, n_disc + 1):
        g = c * (i / n_disc)
        pts.append(np.concatenate([g * h, np.full((P, 1), h)], 1))
    disc = np.concatenate(pts)
    nrm.append(np.tile([0.0, 0.0, 1.0], (len(disc), 1)))
    for j in range(P):                               # centre fan
        tris.append((0, 1 + j, 1 + (j + 1) % P))
    for i in range(n_disc - 1):
        for j in range(P):
            a0, a1 = ring_index(1, i, j), ring_index(1, i, j + 1)
            b0, b1 = ring_index(1, i + 1, j), ring_index(1, i + 1, j + 1)
            tris += [(a0, b0, b1), (a0, b1, a1)]
    # sphere zone: rings from the crease (t = 0) to the cube edge (t = 1), on the sphere, radial normals
    start = len(disc)
    zone = []
    for i in range(n_sphere + 1):
        t = i / n_sphere
        g = (1 - t) * c + t * b
        d = np.concatenate([g, np.ones((P, 1))], 1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        zone.append(d * radius)
    zone = np.concatenate(zone)
    nrm.append(zone / radius)
    for i in range(n_sphere):
        for j in range(P):
            a0, a1 = ring_index(start, i, j), ring_index(start, i, j + 1)
            b0, b1 = ring_index(start, i + 1, j), ring_index(start, i + 1, j + 1)
            tris += [(a0, b0, b1), (a0, b1, a1)]
    return np.concatenate([disc, zone]), np.concatenate(nrm), np.asarray(tris, np.int64)


def face_frame(normal, up):
    """rotation whose columns are (right, up, normal) of a face seen from outside; local +z -> normal."""
    n, u = np.asarray(normal, float), np.asarray(up, float)
    return np.stack([np.cross(-n, u), u, n], 1)


@lru_cache(maxsize=8)
def _visual_mesh(size, radius, numbering_items, face_up_items, n_disc, n_sphere, m_edge):
    face_up = dict(face_up_items)
    pts0, nrm0, tri0 = _canonical_face(size, radius, n_disc, n_sphere, m_edge)
    P, N, UV, T = [], [], [], []
    off = 0
    for f, n in numbering_items:
        Rf = face_frame(n, face_up[f])
        p, q = pts0 @ Rf.T, nrm0 @ Rf.T
        s = p @ Rf[:, 0] / size + 0.5                 # 0..1 across the face, left to right seen from outside
        t = p @ Rf[:, 1] / size + 0.5                 # 0..1 bottom to top (texture "up")
        col, row = ATLAS[f]
        uv = np.stack([(col + s) / ATLAS_COLS, (ATLAS_ROWS - 1 - row + t) / ATLAS_ROWS], 1)
        P.append(p), N.append(q), UV.append(uv), T.append(tri0 + off)
        off += len(p)
    return np.concatenate(P), np.concatenate(N), np.concatenate(UV), np.concatenate(T)


def visual_mesh(size, radius, numbering: dict, face_up: dict, n_disc=10, n_sphere=8, m_edge=16):
    """(points (V, 3), normals (V, 3), uv (V, 2) in the ATLAS, triangles (T, 3)), counter-clockwise from outside.
    numbering: {number: local normal}; face_up: {number: local direction of the numeral's top}."""
    return _visual_mesh(float(size), float(radius), tuple(sorted((int(f), tuple(n)) for f, n in numbering.items())),
                        tuple(sorted((int(f), tuple(u)) for f, u in face_up.items())), n_disc, n_sphere, m_edge)


def collision_points(size, radius, n_circle=16, n_mid=8, m_edge=4):
    """surface points whose convex hull approximates the die from inside (< 255 points, the PhysX hull limit):
    per face the crease circle and a ring halfway out on the sphere, plus points along the cube edges."""
    h = size / 2
    r0 = flat_radius(size, radius) / h
    out = []
    a = np.arange(n_circle) * 2 * math.pi / n_circle
    am = (np.arange(n_mid) + 0.5) * 2 * math.pi / n_mid
    edge = _square_perimeter(m_edge)
    for axis in range(3):
        for sign in (1.0, -1.0):
            for g in (r0 * np.stack([np.cos(a), np.sin(a)], 1),
                      0.5 * (r0 + 1.0 / np.maximum(np.abs(np.cos(am)), np.abs(np.sin(am))))[:, None]
                      * np.stack([np.cos(am), np.sin(am)], 1),
                      edge):
                d = np.concatenate([g, np.ones((len(g), 1))], 1)
                d /= np.linalg.norm(d, axis=1, keepdims=True)
                p = np.minimum(radius, h / np.abs(d[:, 2:3])) * d          # sphere or face plane, whichever is inside
                p = np.roll(p, axis + 1, 1) if axis != 2 else p             # local z -> the axis
                out.append(p * np.where(np.arange(3) == axis, sign, 1.0))
    pts = np.concatenate(out)
    _, keep = np.unique(np.round(pts, 9), axis=0, return_index=True)
    return pts[np.sort(keep)]


def hull_triangles(points):
    """outward-facing triangles of the convex hull of points (needs scipy)."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(points)
    tris = hull.simplices.copy()
    c = points.mean(0)
    for i, (a, b, d) in enumerate(tris):
        if np.cross(points[b] - points[a], points[d] - points[a]) @ (points[a] - c) < 0:
            tris[i] = (a, d, b)
    return tris


@lru_cache(maxsize=8)
def mass_factors(size, radius, n=160):
    """(volume m^3, k) of the solid, k = I / (m size^2) about a face axis through the centre (1/6 for a cube)."""
    g = (np.arange(n) + 0.5) / n * size - size / 2
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    inside = x * x + y * y + z * z <= radius * radius
    vol = inside.mean() * size ** 3
    k = float(((y * y + z * z) * inside).sum() / inside.sum()) / size ** 2
    return float(vol), k
