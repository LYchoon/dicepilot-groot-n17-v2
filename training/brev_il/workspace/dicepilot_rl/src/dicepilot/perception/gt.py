"""Ground-truth helpers for the D2 smoke test: per-view visibility / readability classes and query construction.

A die in a view is
  required : visible fraction >= REQ_FRAC of its projected silhouette (must be listed),
  optional : visible but less (stacked-under, cut by the image border, mostly hidden): ignored if missed, not a false
             positive if listed,
  absent   : not visible.
Its top number is "readable" when >= READ_FRAC of the top face's projected area is visible and the face is not at a
grazing angle; same for the side face that looks at the camera ("cam_face", the expected "front" answer).
"""
import math
import zlib

import numpy as np

D = 0.03
REQ_FRAC = 0.4
READ_FRAC = 0.6
TOP_COS = 0.3
SIDE_COS = 0.35


def cam_frame(eye, target, up_hint):
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross(np.asarray(up_hint, float), f)
    left /= np.linalg.norm(left)
    return f, left, np.cross(f, left)


def project(pts, v):
    f, left, up = cam_frame(v["eye"], v["target"], v["up_hint"])
    Rc = np.stack([-left, -up, f], 1)
    pc = (np.asarray(pts, float) - np.asarray(v["eye"], float)) @ Rc
    uv = pc @ np.asarray(v["K"]).T
    return uv[:, :2] / uv[:, 2:3]


def poly_area(p):
    """area of the convex hull of 2-D points (monotone chain + shoelace), clipped to nothing (raw)."""
    p = sorted(map(tuple, np.asarray(p, float)))
    if len(p) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    h = np.array(lo[:-1] + hi[:-1])
    x, y = h[:, 0], h[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def clip_area(poly_pts, w, h):
    """projected convex polygon area inside the image (Sutherland-Hodgman on the hull)."""
    p = sorted(map(tuple, np.asarray(poly_pts, float)))
    # hull
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    poly = lo[:-1] + hi[:-1]
    for axis, val, keep_ge in ((0, 0.0, True), (0, float(w), False), (1, 0.0, True), (1, float(h), False)):
        out = []
        for i in range(len(poly)):
            a, b = poly[i - 1], poly[i]
            ina = a[axis] >= val if keep_ge else a[axis] <= val
            inb = b[axis] >= val if keep_ge else b[axis] <= val
            if inb:
                if not ina:
                    t = (val - a[axis]) / (b[axis] - a[axis])
                    out.append(tuple(a[k] + t * (b[k] - a[k]) for k in range(2)))
                out.append(b)
            elif ina:
                t = (val - a[axis]) / (b[axis] - a[axis])
                out.append(tuple(a[k] + t * (b[k] - a[k]) for k in range(2)))
        poly = out
        if not poly:
            return 0.0
    if len(poly) < 3:
        return 0.0
    x = np.array([q[0] for q in poly])
    y = np.array([q[1] for q in poly])
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def face_corners(d, normal_world):
    """4 world corners of the die face with the given world normal."""
    R = np.array(d["R"])
    c = np.array(d["center"])
    n = np.asarray(normal_world, float)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    fc = c + n * D / 2
    return np.array([fc + s * u * D / 2 + t * v * D / 2 for s in (-1, 1) for t in (-1, 1)])


def world_normal_of(d, num):
    """world normal of the face showing `num` (local canonical faces, see layouts.FACE_NUM)."""
    from .layouts import FACE_NUM
    R = np.array(d["R"])
    for n, k in FACE_NUM.items():
        if k == num:
            return R @ np.array(n, float)
    raise KeyError(num)


def view_dice(gt, view):
    """per-die dict for one view with classes and readability. Keys: id, color, top, cam_face, cls, top_ok, front_ok,
    bbox (visible bbox, or projected if not visible), vis_frac, ..."""
    v = gt["views"][view]
    w, h = v["res"]
    out = []
    for vd in v["dice"]:
        d = gt["dice"][vd["id"]]
        R = np.array(d["R"])
        c = np.array(d["center"])
        signs = np.array(list(np.ndindex(2, 2, 2)), float) * 2 - 1
        corners = c + (signs * D / 2) @ R.T
        sil = clip_area(project(corners, v), w, h)
        full_sil = poly_area(project(corners, v))
        vis_frac = vd["vis_px"] / sil if sil > 1 else 0.0
        top_area = clip_area(project(face_corners(d, world_normal_of(d, d["top"])), v), w, h)
        cam_area = clip_area(project(face_corners(d, world_normal_of(d, vd["cam_face"])), v), w, h)
        top_frac = vd["top_px"] / top_area if top_area > 1 else 0.0
        cam_frac = vd["cam_face_px"] / cam_area if cam_area > 1 else 0.0
        min_px = 80.0 * (w * h) / (1280 * 720)
        in_img = sil / full_sil if full_sil > 1 else 0.0
        if vd["vis_px"] <= 0:
            cls = "absent"
        elif vis_frac >= REQ_FRAC and vd["vis_px"] >= min_px and in_img >= 0.5:
            cls = "required"
        else:
            cls = "optional"
        out.append({"id": vd["id"], "color": d["color"], "top": d["top"], "cam_face": vd["cam_face"], "cls": cls,
                    "vis_frac": round(min(vis_frac, 1.5), 3), "vis_px": vd["vis_px"], "in_img": round(in_img, 3),
                    "top_frac": round(min(top_frac, 1.5), 3), "cam_frac": round(min(cam_frac, 1.5), 3),
                    "top_ok": cls == "required" and top_frac >= READ_FRAC and vd["top_cos"] >= TOP_COS,
                    "front_ok": cls == "required" and cam_frac >= READ_FRAC and vd["cam_face_cos"] >= SIDE_COS,
                    "top_angle": vd["top_angle"], "cam_face_angle": vd["cam_face_angle"], "top_cos": vd["top_cos"],
                    "bbox": vd["bbox_vis"] if vd["bbox_vis"] else vd["bbox_proj"], "bbox_proj": vd["bbox_proj"],
                    "stacked_on": d.get("stacked_on"), "touching": d.get("touching"),
                    "is_under": any(o.get("stacked_on") == d["id"] for o in gt["dice"]),
                    "size_px": math.sqrt(max(sil, 1.0))})
    return out


def _rng(*keys):
    return np.random.default_rng(zlib.crc32("|".join(map(str, keys)).encode()))


def make_queries(gt, view):
    """grounding queries for one view (deterministic):
       present : (colour, top) unique in the scene, target required with readable top in this view
       absent  : a colour present in the scene with a top number no die of that colour shows
       front   : (non-top views) colour with >= 2 required dice whose camera-facing numbers differ and are readable
    Returns [{qid, kind, colour, n, target (die id or None)}]."""
    vd = view_dice(gt, view)
    rng = _rng(gt["scene"], view.split("_")[0])  # same query for the 720p and 480p render of a camera
    qs = []
    pairs = [(d["color"], d["top"]) for d in gt["dice"]]
    cand = [d for d in vd if d["top_ok"] and pairs.count((d["color"], d["top"])) == 1]
    if cand:
        t = cand[int(rng.integers(len(cand)))]
        qs.append({"qid": "present", "kind": "top", "colour": t["color"], "n": int(t["top"]), "target": t["id"]})
    cols = sorted({d["color"] for d in gt["dice"]})
    col = cols[int(rng.integers(len(cols)))]
    free = [n for n in range(1, 7) if (col, n) not in pairs]
    if free:
        qs.append({"qid": "absent", "kind": "top", "colour": col, "n": int(free[int(rng.integers(len(free)))]), "target": None})
    if not view.startswith("top"):
        groups = {}
        for d in vd:
            if d["cls"] == "required":
                groups.setdefault(d["color"], []).append(d)
        opts = []
        for col, ds in sorted(groups.items()):
            if len(ds) < 2:
                continue
            for d in ds:
                others = [o for o in ds if o["id"] != d["id"]]
                if d["front_ok"] and all(o["cam_face"] != d["cam_face"] for o in others):
                    opts.append(d)
        if opts:
            t = opts[int(rng.integers(len(opts)))]
            qs.append({"qid": "front", "kind": "front", "colour": t["color"], "n": int(t["cam_face"]), "target": t["id"]})
    return qs
