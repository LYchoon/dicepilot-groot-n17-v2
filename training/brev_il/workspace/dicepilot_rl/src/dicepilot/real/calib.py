"""Camera and joint calibration for the real SO-ARM101 set-up (docs/Real_Arm_Port_Plan_v0.1.md, stage R0 item 4).

Everything the real backend needs to put real frames and real joint readings into the sim's frames:
  - intrinsics      K and distortion of the side / wrist camera from ChArUco photo bursts (cam_probe.py --burst);
  - undistort       the perception code assumes a pinhole camera (distractor_mask.project, the silhouette fit), so the
                    real backend undistorts every side frame and hands K_new on;
  - extrinsics      T_env_cam_opengl of the fixed side camera from the board lying flat on the mat at a
                    ruler-measured spot, in exactly the convention of DicePilotScene.camera_info (camera axes
                    OpenGL / USD: -z forward, +y up; T maps camera coordinates to env-local);
  - joint offsets   per-joint LeRobot-unit offsets (and optional scales) between the real arm's calibration and the
                    sim's SO101_USD_MAPPING, fitted from hand-guided fingertip touches on marked spots through the sim
                    kinematics (dice_twin.kin), plus the IK target for a mark (touch test).

Frames. Env-local is the sim's frame (dicepilot.scene.spec): metres, z up, +x away from the robot over the mat, +y the
robot's left. Its origin is not a point one can put a ruler on: the robot base link sits at (-0.05, 0, 0), the
shoulder-pan axis at (-0.0269, +0.0208), the base's front face at x = -0.0011 and the base's bottom (the table) at
z = 0.0301 (configs/so101_chain.json, configs/so101_link_points.npz). The arm's centre line is therefore 20.8 mm to
the LEFT of env y = 0. Everything the user measures with a ruler is taken in the "ruler frame": origin at the middle
of the base's front edge on the table, x forward (perpendicular to the front edge), y to the robot's left along the
front edge (right is negative), millimetres. ruler_to_env() adds (-1.1, +20.8) mm. The mat top is the table plus the
mat thickness (6 mm EVA -> z = 0.0361; the sim's mat floats at 0.035).

Joint convention used everywhere: a_sim = (a_real - offset) / scale, a_real = a_sim * scale + offset, in LeRobot
units (arm -100..100, gripper 0..100, use_degrees=false); a_sim maps to radians through dicepilot.data.units.

Pure numpy + OpenCV >= 4.7 (cv2.aruco.CharucoDetector; the 4.6 contrib ChArUco code mislabels corners on the
synthetic tests, ~2 px rms, so it is refused). The joint part imports torch (dice_twin.kin) only when called.
"""
from __future__ import annotations

import functools
import glob
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"
BOARD_JSON = CONFIG_DIR / "calib" / "charuco_7x5_35mm.json"
GL_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])       # OpenCV camera (x right, y down, z forward) <-> OpenGL (y up, -z fwd)
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")


# ===================================================================================== frames
@functools.lru_cache(maxsize=None)
def robot_reference(config_dir: str | None = None) -> dict:
    """Physical reference points of the robot in env-local metres, read from the Workshop chain and collision cloud:
    pan_xy   the shoulder-pan axis (= dicepilot.tasks.PAN_AXIS),
    front_x  the base's front face (largest env x of the base cloud at table height),
    table_z  the base's bottom = the table the robot and the mat stand on,
    ruler_origin  (front_x, pan_y): the middle of the base's front edge, origin of the ruler frame."""
    cdir = Path(config_dir) if config_dir else CONFIG_DIR
    chain = json.loads((cdir / "so101_chain.json").read_text())
    bp = chain["base_pose_world"]
    Rb = quat_to_mat(bp["quat_wxyz"])
    pb = np.asarray(bp["pos"], float)
    pan = Rb @ np.asarray(chain["joints"][0]["p0"], float) + pb
    pts = np.load(cdir / "so101_link_points.npz")["base"].astype(float) @ Rb.T + pb
    table_z = float(pts[:, 2].min())
    low = pts[pts[:, 2] < table_z + 0.004]
    front_x = float(low[:, 0].max())
    return {"pan_xy": (float(pan[0]), float(pan[1])), "front_x": front_x, "table_z": table_z,
            "ruler_origin": (front_x, float(pan[1]))}


def ruler_to_env(xy_mm) -> np.ndarray:
    """(..., 2) ruler-frame millimetres -> env-local metres (xy)."""
    o = np.asarray(robot_reference()["ruler_origin"])
    return np.asarray(xy_mm, float) / 1000.0 + o


def env_to_ruler(xy_m) -> np.ndarray:
    """(..., 2) env-local metres -> ruler-frame millimetres."""
    o = np.asarray(robot_reference()["ruler_origin"])
    return (np.asarray(xy_m, float) - o) * 1000.0


def mat_top_z(mat_thick_mm: float = 6.0) -> float:
    """env z of the real mat's top: the table under the robot base plus the mat thickness."""
    return robot_reference()["table_z"] + mat_thick_mm / 1000.0


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def spec_camera_T(cam) -> np.ndarray:
    """T_env_cam_opengl of a world-mounted spec camera (spec.cameras[name], convention "opengl")."""
    assert cam.parent == "world" and cam.convention == "opengl", (cam.parent, cam.convention)
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(cam.quat)
    T[:3, 3] = cam.pos
    return T


def spec_camera_K(cam) -> np.ndarray:
    fx, fy, cx, cy = cam.intrinsics()
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def cv_to_gl(T_env_cam_cv) -> np.ndarray:
    return np.asarray(T_env_cam_cv, float) @ GL_FROM_CV


def gl_to_cv(T_env_cam_gl) -> np.ndarray:
    return np.asarray(T_env_cam_gl, float) @ GL_FROM_CV


def rt_to_T(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def pose_difference(T_a, T_b) -> dict:
    """How camera pose b differs from a (both T_env_cam_opengl): position (mm, env axes), total rotation (deg), and the
    change of the viewing direction (azimuth / elevation of the optical axis) and of the roll about it."""
    T_a, T_b = np.asarray(T_a, float), np.asarray(T_b, float)
    dp = (T_b[:3, 3] - T_a[:3, 3]) * 1000.0
    dR = T_a[:3, :3].T @ T_b[:3, :3]
    ang = math.degrees(math.acos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))

    def view(T):
        f = -T[:3, 2]                                     # optical axis (OpenGL -z) in env
        up = T[:3, 1]
        az = math.degrees(math.atan2(f[1], f[0]))
        el = math.degrees(math.asin(np.clip(f[2], -1, 1)))
        # roll: angle of the camera's up vector from the projection of env +z onto the image plane
        zp = np.array([0, 0, 1.0]) - f * f[2]
        zp = zp / (np.linalg.norm(zp) + 1e-12)
        roll = math.degrees(math.atan2(np.dot(np.cross(zp, up), f), np.dot(zp, up)))
        return az, el, roll

    a, b = view(T_a), view(T_b)
    wrap = lambda d: (d + 180.0) % 360.0 - 180.0  # noqa: E731
    return {"dpos_mm": dp.round(2).tolist(), "dpos_norm_mm": round(float(np.linalg.norm(dp)), 2),
            "rot_deg": round(ang, 3), "d_azimuth_deg": round(wrap(b[0] - a[0]), 3),
            "d_elevation_deg": round(b[1] - a[1], 3), "d_roll_deg": round(wrap(b[2] - a[2]), 3)}


# ===================================================================================== board
def load_board_spec(path=None) -> dict:
    return json.loads(Path(path or BOARD_JSON).read_text())


def has_charuco() -> bool:
    return hasattr(cv2, "aruco") and hasattr(cv2.aruco, "CharucoDetector")


def make_board(spec: dict | None = None):
    if not has_charuco():
        raise RuntimeError(f"OpenCV {cv2.__version__}: need >= 4.7 (cv2.aruco.CharucoDetector); use envs/vision or "
                           "the LeRobot venv")
    s = spec or load_board_spec()
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, s["dictionary"]))
    b = cv2.aruco.CharucoBoard((s["squares_x"], s["squares_y"]), s["square_mm"] / 1000.0, s["marker_mm"] / 1000.0, d)
    b.setLegacyPattern(bool(s.get("legacy_pattern", False)))
    return b


def board_corners(board) -> np.ndarray:
    """(N, 3) inner chessboard corners in the board frame (metres), row index = ChArUco corner id."""
    return np.asarray(board.getChessboardCorners(), np.float64).reshape(-1, 3)


def board_outline(board) -> np.ndarray:
    """(4, 3) outer corners of the checker pattern in the board frame, in the order of the inner-corner bounding
    box: (min x, min y), (max x, min y), (max x, max y), (min x, max y). The outer squares of a 7 x 5 board are
    all black, so these are sharp black corners on the white paper."""
    c = board_corners(board)
    sq = board.getSquareLength()
    x0, y0 = c[:, 0].min() - sq, c[:, 1].min() - sq
    x1, y1 = c[:, 0].max() + sq, c[:, 1].max() + sq
    return np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], float)


def board_image(board, size_px: tuple) -> np.ndarray:
    """the board pattern alone (no margin), uint8, size_px = (width, height)."""
    return board.generateImage(tuple(size_px), marginSize=0, borderBits=1)


def detect_charuco(img, board, K=None, dist=None):
    """ChArUco inner corners in an image: (uv (n, 2) float64, ids (n,) int) or (None, None). With K / dist the
    corners are interpolated through the calibrated camera (better under distortion); every corner is then refined
    once more (refine_corners)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cp = cv2.aruco.CharucoParameters()
    if K is not None:
        cp.cameraMatrix = np.asarray(K, np.float64)
        cp.distCoeffs = np.asarray(dist, np.float64).reshape(1, -1)
    dp = cv2.aruco.DetectorParameters()
    dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    cc, ci, _, _ = cv2.aruco.CharucoDetector(board, cp, dp).detectBoard(gray)
    if ci is None or len(ci) == 0:
        return None, None
    uv, ids = np.asarray(cc, np.float64).reshape(-1, 2), np.asarray(ci, int).ravel()
    return refine_corners(gray, uv), ids


def refine_corners(gray, uv) -> np.ndarray:
    """cornerSubPix again on the detector's corners. The ChArUco detector's own corners sit +0.5 px off in u and v
    (OpenCV 4.11; measured on synthetic renders against the true projection: bias 0.49 / 0.49 px, rms
    0.70 px; after this step bias < 0.05 px, rms 0.05-0.25 px). The window half-size is 12 % of the smallest corner
    spacing (2..6 px): a marker starts 4.5 mm (13 % of a square) from each corner and must stay outside it."""
    if len(uv) > 1:
        d = np.sqrt(((uv[:, None] - uv[None]) ** 2).sum(-1)) + np.eye(len(uv)) * 1e9
        win = int(np.clip(0.12 * np.percentile(d.min(1), 10), 2, 6))
    else:
        win = 3
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    out = cv2.cornerSubPix(gray, uv.astype(np.float32).reshape(-1, 1, 2).copy(), (win, win), (-1, -1), crit)
    return out.reshape(-1, 2).astype(np.float64)


def _usable(uv, ids, board, min_corners) -> bool:
    """enough corners, and not all on one line (a collinear set gives no homography)."""
    if ids is None or len(ids) < min_corners:
        return False
    P = board_corners(board)[ids, :2]
    s = np.linalg.svd(P - P.mean(0), compute_uv=False)
    return s[1] > 0.2 * board.getSquareLength() * math.sqrt(len(ids))


# ===================================================================================== images
def list_images(spec) -> list[str]:
    """a directory (burst_*.png if there are any, else every image), a glob, or a list of either."""
    specs = [spec] if isinstance(spec, (str, Path)) else list(spec)
    out = []
    for s in specs:
        s = os.path.expanduser(str(s))
        if os.path.isdir(s):
            files = sorted(glob.glob(os.path.join(s, "burst_*.png")))
            cams = {os.path.basename(f).rsplit("_", 1)[0] for f in files}      # burst_video0_07.png -> burst_video0
            if len(cams) > 1:
                raise ValueError(f"{s} holds bursts of {len(cams)} cameras ({', '.join(sorted(cams))}): pass a glob "
                                 f"such as '{s}/{sorted(cams)[0]}_*.png'")
            out += files or sorted(f for f in glob.glob(os.path.join(s, "*")) if f.lower().endswith(IMAGE_EXT))
        else:
            out += sorted(f for f in glob.glob(s) if f.lower().endswith(IMAGE_EXT))
    return out


def read_images(spec) -> list[tuple[str, np.ndarray]]:
    out = []
    for f in list_images(spec):
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is not None:
            out.append((f, img))
    return out


# ===================================================================================== intrinsics
def calibrate_intrinsics(images, board, k3: bool = False, min_corners: int = 8, reject_px: float = 1.0,
                         reject_factor: float = 3.0) -> dict:
    """images: [(name, img)] of one camera, all the same size. Pinhole + 5-coefficient distortion (k3 fixed at 0
    unless k3=True). Views whose rms error is above max(reject_px, reject_factor x median) after the first fit are
    dropped and the fit repeated once. Returns K, dist, width, height, rms_px, n_used, per_view, coverage."""
    obj_all = board_corners(board).astype(np.float32)
    names, objs, imgs, skipped = [], [], [], []
    size = None
    for name, img in images:
        h, w = img.shape[:2]
        if size is None:
            size = (w, h)
        if (w, h) != size:
            skipped.append({"file": name, "why": f"size {w}x{h} != {size[0]}x{size[1]}"})
            continue
        uv, ids = detect_charuco(img, board)
        if not _usable(uv, ids, board, min_corners):
            skipped.append({"file": name, "why": f"{0 if ids is None else len(ids)} corners"})
            continue
        names.append(name)
        objs.append(obj_all[ids].reshape(-1, 1, 3))
        imgs.append(uv.astype(np.float32).reshape(-1, 1, 2))
    if len(objs) < 4:
        raise ValueError(f"only {len(objs)} usable views (need >= 4); skipped: {skipped}")
    flags = 0 if k3 else cv2.CALIB_FIX_K3

    def fit(idx):
        rms, K, dist, rv, tv = cv2.calibrateCamera([objs[i] for i in idx], [imgs[i] for i in idx], size, None, None,
                                                   flags=flags)
        errs = []
        for j, i in enumerate(idx):
            p, _ = cv2.projectPoints(objs[i], rv[j], tv[j], K, dist)
            errs.append(float(np.sqrt(np.mean(np.sum((p - imgs[i]) ** 2, -1)))))
        return rms, K, dist, np.asarray(errs)

    idx = list(range(len(objs)))
    rms, K, dist, errs = fit(idx)
    thr = max(reject_px, reject_factor * float(np.median(errs)))
    bad = [i for i, e in zip(idx, errs) if e > thr]
    if bad and len(idx) - len(bad) >= 4:
        for i in bad:
            skipped.append({"file": names[i], "why": f"rms {errs[idx.index(i)]:.2f} px > {thr:.2f} px"})
        idx = [i for i in idx if i not in bad]
        rms, K, dist, errs = fit(idx)
    per_view = [{"file": os.path.basename(names[i]), "n_corners": int(len(objs[i])), "err_px": round(float(e), 4)}
                for i, e in zip(idx, errs)]
    # coverage: share of a 6 x 4 grid over the image that has at least one detected corner
    grid = np.zeros((4, 6), bool)
    for i in idx:
        uv = imgs[i].reshape(-1, 2)
        gx = np.clip((uv[:, 0] / size[0] * 6).astype(int), 0, 5)
        gy = np.clip((uv[:, 1] / size[1] * 4).astype(int), 0, 3)
        grid[gy, gx] = True
    return {"K": K.tolist(), "dist": np.asarray(dist).ravel().tolist(), "width": size[0], "height": size[1],
            "rms_px": round(float(rms), 4), "n_used": len(idx), "n_images": len(images), "per_view": per_view,
            "skipped": skipped, "coverage": round(float(grid.mean()), 3), "k3_free": bool(k3),
            "hfov_deg": round(math.degrees(2 * math.atan(size[0] / (2 * K[0, 0]))), 2)}


# ===================================================================================== undistortion
@functools.lru_cache(maxsize=8)
def _undistort_maps(K_bytes, dist_bytes, w, h, alpha):
    K = np.frombuffer(K_bytes, np.float64).reshape(3, 3)
    dist = np.frombuffer(dist_bytes, np.float64)
    K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K_new, (w, h), cv2.CV_16SC2)
    return m1, m2, K_new


def new_camera_matrix(K, dist, size, alpha: float = 0.0) -> np.ndarray:
    """K_new that undistort() produces for images of size (w, h)."""
    K = np.ascontiguousarray(K, np.float64)
    dist = np.ascontiguousarray(np.asarray(dist, np.float64).ravel())
    return _undistort_maps(K.tobytes(), dist.tobytes(), int(size[0]), int(size[1]), float(alpha))[2].copy()


def undistort(img, K, dist, alpha: float = 0.0):
    """-> (img_u, K_new): the pinhole image the perception code expects and its intrinsics. alpha 0 keeps only valid
    pixels (no black border; the field of view shrinks slightly), alpha 1 keeps every source pixel. Same size as the
    input; the remap tables are cached per (K, dist, size, alpha), so calling this on every frame is cheap."""
    h, w = img.shape[:2]
    K = np.ascontiguousarray(K, np.float64)
    dist = np.ascontiguousarray(np.asarray(dist, np.float64).ravel())
    m1, m2, K_new = _undistort_maps(K.tobytes(), dist.tobytes(), w, h, float(alpha))
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), K_new.copy()


# ===================================================================================== extrinsics
def solve_board_pose(views, board, K, dist, min_corners: int = 6):
    """One PnP over all views of a board that did not move (fixed camera): views [(name, img)].
    Returns T_cam_board (OpenCV camera), per-view rows {file, n_corners, err_px}, and the stacked (ids, uv)."""
    P = board_corners(board)
    ids_all, uv_all, rows = [], [], []
    for name, img in views:
        uv, ids = detect_charuco(img, board, K, dist)
        if not _usable(uv, ids, board, min_corners):
            rows.append({"file": os.path.basename(name), "n_corners": 0 if ids is None else int(len(ids)),
                         "err_px": None})
            continue
        ids_all.append(ids)
        uv_all.append(uv)
        rows.append({"file": os.path.basename(name), "n_corners": int(len(ids)), "err_px": None, "_k": len(ids_all) - 1})
    if not ids_all:
        raise ValueError("board not found in any view: " + ", ".join(r["file"] for r in rows))
    ids, uv = np.concatenate(ids_all), np.concatenate(uv_all)
    obj = P[ids]
    K, dist = np.asarray(K, np.float64), np.asarray(dist, np.float64).ravel()
    ok, rv, tv = cv2.solvePnP(obj, uv, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rv, tv = cv2.solvePnP(obj, uv, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    rv, tv = cv2.solvePnPRefineLM(obj, uv, K, dist, rv, tv)
    for r in rows:
        k = r.pop("_k", None)
        if k is not None:
            p, _ = cv2.projectPoints(P[ids_all[k]], rv, tv, K, dist)
            r["err_px"] = round(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - uv_all[k]) ** 2, 1)))), 4)
    return rt_to_T(rv, tv), rows, (ids, uv)


def board_in_env(T_cam_board, board, near_left_m, near_right_m, z_top, camera_side: str = "left",
                 edge_tol_m: float = 0.015):
    """Place the board in env-local coordinates from the two ruler-measured outer corners nearest the arm.

    The board lies face up on the mat, so its printed face (the side the camera sees) points to +z. Which two of its
    four outer corners were measured, and in which order, is found by elimination: the measured spacing picks the
    long (245 mm) or the short (175 mm) edge; the other two corners must lie farther from the arm (+x); of the two
    parallel edges that remain, the one that puts the camera on `camera_side` of the board (left = +y, the confirmed
    side-camera position) wins. Returns T_env_board (4x4) and a report {edge_mm, measured_mm, corner ids, ...}."""
    out = board_outline(board)
    T = np.asarray(T_cam_board, float)
    cam_b = -T[:3, :3].T @ T[:3, 3]                     # camera centre in the board frame
    F = np.eye(3) if cam_b[2] > 0 else np.diag([1.0, -1.0, -1.0])   # board frame -> printed face up (+z)
    L, R = np.asarray(near_left_m, float), np.asarray(near_right_m, float)
    meas = float(np.linalg.norm(L - R))
    side = {"left": 1.0, "right": -1.0}[camera_side]
    cands = []
    for i in range(4):
        for j in ((i + 1) % 4, (i + 3) % 4):            # adjacent corners, both orders
            edge = float(np.linalg.norm(out[i] - out[j]))
            if abs(edge - meas) > edge_tol_m:
                continue
            a, b = (F @ out[i])[:2], (F @ out[j])[:2]
            # 2D rigid fit (rotation about z + shift) of (a, b) onto (L, R)
            ang = math.atan2(*(R - L)[::-1]) - math.atan2(*(b - a)[::-1])
            c, s = math.cos(ang), math.sin(ang)
            Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            Rot = Rz @ F
            t = np.r_[(L + R) / 2 - (Rz[:2, :2] @ ((a + b) / 2)), z_top]
            Teb = np.eye(4)
            Teb[:3, :3], Teb[:3, 3] = Rot, t
            pts = out @ Rot.T + t
            others = [k for k in range(4) if k not in (i, j)]
            if pts[others, 0].mean() < (L[0] + R[0]) / 2 + 0.25 * min(meas, edge):
                continue                                # board would reach back towards the arm
            T_env_cam = Teb @ np.linalg.inv(T)
            cam_env = T_env_cam[:3, 3]
            if cam_env[2] < z_top + 0.05:
                continue
            if side * (cam_env[1] - pts[:, 1].mean()) <= 0:
                continue
            fit = [float(np.linalg.norm(pts[i, :2] - L)), float(np.linalg.norm(pts[j, :2] - R))]
            cands.append((Teb, {"corner_left": i, "corner_right": j, "edge_mm": round(edge * 1000, 1),
                                "measured_mm": round(meas * 1000, 1),
                                "spacing_error_mm": round((meas - edge) * 1000, 1),
                                "corner_fit_mm": [round(1000 * f, 2) for f in fit]}))
    if len(cands) != 1:
        raise ValueError(f"{len(cands)} board placements fit the ruler numbers (corners {meas * 1000:.1f} mm apart; "
                         f"edges are {np.linalg.norm(out[0] - out[1]) * 1000:.0f} / "
                         f"{np.linalg.norm(out[1] - out[2]) * 1000:.0f} mm): check the measurement and --camera_side")
    return cands[0]


def calibrate_extrinsics(placements, board, K, dist, z_top, camera_side: str = "left", min_corners: int = 6) -> dict:
    """Fixed camera, board flat on the mat at one or more ruler-measured placements.
    placements: [{"images": [(name, img)], "near_left_mm": (x, y), "near_right_mm": (x, y)}] in the ruler frame.
    z_top: env z of the board's top surface (mat top + board thickness).
    The final pose is one PnP over every corner of every placement in env coordinates; the per-placement poses are
    kept to show how far the placements agree (ruler error). Returns T_env_cam_opengl and the reports."""
    K, dist = np.asarray(K, np.float64), np.asarray(dist, np.float64).ravel()
    P = board_corners(board)
    env_pts, uv_pts, reps, per_T = [], [], [], []
    for k, pl in enumerate(placements):
        T_cb, rows, (ids, uv) = solve_board_pose(pl["images"], board, K, dist, min_corners)
        L, R = ruler_to_env(pl["near_left_mm"]), ruler_to_env(pl["near_right_mm"])
        T_eb, info = board_in_env(T_cb, board, L, R, z_top, camera_side)
        T_ec = T_eb @ np.linalg.inv(T_cb)
        per_T.append(T_ec)
        env_pts.append(P[ids] @ T_eb[:3, :3].T + T_eb[:3, 3])
        uv_pts.append(uv)
        reps.append({"placement": k, "near_left_mm": list(pl["near_left_mm"]), "near_right_mm": list(pl["near_right_mm"]),
                     "views": rows, "T_env_board": T_eb.round(6).tolist(), **info,
                     "T_env_cam_opengl": cv_to_gl(T_ec).round(6).tolist()})
    X, U = np.concatenate(env_pts), np.concatenate(uv_pts)
    T0 = np.linalg.inv(per_T[0])
    rv0, tv0 = cv2.Rodrigues(T0[:3, :3])[0], T0[:3, 3].reshape(3, 1)
    ok, rv, tv = cv2.solvePnP(X, U, K, dist, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    rv, tv = cv2.solvePnPRefineLM(X, U, K, dist, rv, tv)
    T_ce = rt_to_T(rv, tv)
    T_ec = np.linalg.inv(T_ce)
    T_gl = cv_to_gl(T_ec)
    for k, r in enumerate(reps):
        p, _ = cv2.projectPoints(env_pts[k], rv, tv, K, dist)
        r["env_err_px"] = round(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - uv_pts[k]) ** 2, 1)))), 4)
        r["vs_combined"] = pose_difference(T_gl, cv_to_gl(per_T[k]))
        e = mat_plane_error_mm(T_gl, cv_to_gl(per_T[k]), K, z_top)
        r["vs_combined_mat_mm"] = {"median": round(float(np.median(e)), 2), "max": round(float(e.max()), 2)}
    p, _ = cv2.projectPoints(X, rv, tv, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - U) ** 2, 1))))
    board_rms = [v["err_px"] for r in reps for v in r["views"] if v["err_px"] is not None]
    return {"T_env_cam_opengl": T_gl.tolist(), "T_env_cam_opencv": T_ec.tolist(), "env_rms_px": round(rms, 4),
            "board_rms_px": round(float(np.sqrt(np.mean(np.square(board_rms)))), 4), "n_corners": int(len(X)),
            "z_board_top_m": z_top, "camera_side": camera_side, "placements": reps}


# ===================================================================================== projection / overlay
def workspace_grid(n=7) -> np.ndarray:
    """(n * n, 2) env xy over the dice workspace (spec.workspace dice_x / dice_y)."""
    from ..scene.spec import WorkspaceSpec
    w = WorkspaceSpec()
    gx, gy = np.meshgrid(np.linspace(*w.dice_x, n), np.linspace(*w.dice_y, n))
    return np.c_[gx.ravel(), gy.ravel()]


def mat_plane_error_mm(T_ref_gl, T_est_gl, K, z, xy=None) -> np.ndarray:
    """How far apart (mm, per point) the two camera poses put mat points: each point (xy, z) is projected with
    T_ref and the pixel cast back onto the plane z with T_est. This, not the camera position, is what the
    perception's xy error sees (a ruler error moves the camera along a direction that hardly changes it)."""
    xy = workspace_grid() if xy is None else np.asarray(xy, float).reshape(-1, 2)
    P = np.c_[xy, np.full(len(xy), z)]
    K = np.asarray(K, float)
    uv = project_gl(P, K, T_ref_gl)
    T = np.asarray(T_est_gl, float)
    d = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], -(uv[:, 1] - K[1, 2]) / K[1, 1], -np.ones(len(uv))] @ T[:3, :3].T
    Q = T[:3, 3] + ((z - T[2, 3]) / d[:, 2])[:, None] * d
    return np.linalg.norm(Q[:, :2] - xy, axis=1) * 1000.0


def camera_info(K_new, T_env_cam_gl, width, height) -> dict:
    """the dict DicePilotScene.camera_info returns, for a real (undistorted) camera."""
    return {"K": np.asarray(K_new, float).tolist(), "T_env_cam_opengl": np.asarray(T_env_cam_gl, float).tolist(),
            "width": int(width), "height": int(height)}


def load_camera_info(k_json, t_json=None, alpha: float = 0.0) -> dict:
    """configs/calib/<cam>_K_<tag>.json (+ side_T_<tag>.json) -> camera_info of the undistorted frames plus
    K_raw / dist for undistort(). Without t_json there is no T (wrist camera)."""
    kd = json.loads(Path(k_json).read_text())
    K, dist = np.asarray(kd["K"], float), np.asarray(kd["dist"], float)
    K_new = new_camera_matrix(K, dist, (kd["width"], kd["height"]), alpha)
    T = json.loads(Path(t_json).read_text())["T_env_cam_opengl"] if t_json else np.eye(4)
    ci = camera_info(K_new, T, kd["width"], kd["height"])
    ci.update(K_raw=K.tolist(), dist=dist.tolist(), alpha=alpha, has_T=bool(t_json))
    return ci


def project_gl(pts, K, T_env_cam_gl) -> np.ndarray:
    """env points (N, 3) -> pixels (N, 2) of a pinhole (undistorted) camera; the same maths as
    dicepilot.perception.distractor_mask.project(pts, camera_from_T(K, T))."""
    T = np.asarray(T_env_cam_gl, float)
    K = np.asarray(K, float)
    pc = (np.asarray(pts, float).reshape(-1, 3) - T[:3, 3]) @ T[:3, :3]
    return np.stack([K[0, 2] + K[0, 0] * pc[:, 0] / -pc[:, 2], K[1, 2] - K[1, 1] * pc[:, 1] / -pc[:, 2]], 1)


def _square(cx, cy, h, z):
    return np.array([[cx - h, cy - h, z], [cx + h, cy - h, z], [cx + h, cy + h, z], [cx - h, cy + h, z]])


def scene_polylines(spec, z) -> dict:
    """named closed polylines (env metres) of the taped / physical things on the mat at height z."""
    m, zn, sl = spec.mat, spec.zone, spec.slot
    (x0, x1), (y0, y1) = m.x_range, m.y_range
    return {
        "mat": np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]),
        "zone_inner": _square(zn.centre[0], zn.centre[1], zn.inner / 2, z),
        "zone_outer": _square(zn.centre[0], zn.centre[1], zn.inner / 2 + zn.tape, z),
        "slot_inner": _square(sl.centre[0], sl.centre[1], sl.inner / 2, z),
        "slot_outer": _square(sl.centre[0], sl.centre[1], sl.inner / 2 + sl.tape, z),
    }


def draw_overlay(img_u, K_new, T_env_cam_gl, spec, z_mat, boards=(), note: str = "") -> np.ndarray:
    """Undistorted frame with the sim's tape / mat outlines (and the ruler-placed board outlines) projected in.
    The real tape should lie on the drawn lines; the plan's pass condition is 3 px at the zone corners."""
    out = img_u.copy()
    H, W = out.shape[:2]

    def poly(P, colour, thick=1, corners=False):
        uv = project_gl(P, K_new, T_env_cam_gl)
        if not np.all(np.isfinite(uv)):
            return
        pts = np.round(uv * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, colour, thick, cv2.LINE_AA, shift=4)
        if corners:
            for u, v in uv:
                if 0 <= u < W and 0 <= v < H:
                    cv2.drawMarker(out, (int(round(u)), int(round(v))), colour, cv2.MARKER_CROSS, 9, 1)

    lines = scene_polylines(spec, z_mat)
    poly(lines["mat"], (255, 128, 0), 1, True)
    poly(lines["zone_inner"], (0, 255, 255), 1, True)
    poly(lines["zone_outer"], (0, 200, 255), 1, True)
    poly(lines["slot_inner"], (255, 0, 255), 1, True)
    poly(lines["slot_outer"], (200, 0, 200), 1, True)
    for B in boards:
        poly(B, (0, 255, 0), 1, True)
    # ruler frame: origin (middle of the base's front edge) and 10 cm along +x / +y at table height
    o = np.r_[robot_reference()["ruler_origin"], robot_reference()["table_z"]]
    ax = project_gl(np.array([o, o + [0.1, 0, 0], o + [0, 0.1, 0]]), K_new, T_env_cam_gl)
    if np.all(np.isfinite(ax)):
        p = [tuple(int(round(c)) for c in a) for a in ax]
        cv2.arrowedLine(out, p[0], p[1], (0, 0, 255), 1, cv2.LINE_AA, tipLength=0.15)
        cv2.arrowedLine(out, p[0], p[2], (0, 255, 0), 1, cv2.LINE_AA, tipLength=0.15)
    legend = ["zone tape (yellow / orange)", "slot P (magenta)", "mat (blue)", "board from ruler (green)",
              "ruler x (red) / y (green)"]
    for k, t in enumerate(([note] if note else []) + legend):
        cv2.putText(out, t, (6, 14 + 13 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ===================================================================================== joints
# Fixed-finger tip in the gripper link frame: the lowest points of the gripper link's collision cloud along the
# pointing direction (-z_g): z_g = -0.1044, x_g -0.0108..-0.0080, y_g ~0 (configs/so101_link_points.npz). It is part
# of the gripper link, so it does not depend on the jaw reading. With the jaw squeezed fully closed (-10 deg) the
# moving jaw's lowest point is 1.9 mm higher (z_g = -0.1025), so with the gripper pointing straight down this tip is
# what touches the mat. (With the jaw 0..20 deg open the moving jaw hangs up to 1.6 mm lower: close it.)
TIP_GRIPPER = (-0.0094, 0.0, -0.1044)
JAW_CLOSED_RAD = math.radians(-10.0)
ARM = 5                                              # joints fitted: pan, lift, elbow, wrist flex, wrist roll
UPZ = np.array([0.0, 0.0, 1.0])                      # z_g for "gripper pointing straight down"


def lerobot_deg_per_unit() -> np.ndarray:
    """(6,) sim degrees per LeRobot unit (SO101_USD_MAPPING)."""
    from ..data.units import HI, LO
    d = (HI - LO) / 200.0
    d[5] = (HI[5] - LO[5]) / 100.0
    return d


class JointCal:
    """a_sim = (a_real - offset) / scale; a_real = a_sim * scale + offset (LeRobot units, (..., 6))."""

    def __init__(self, offset=None, scale=None):
        self.offset = np.zeros(6) if offset is None else np.asarray(offset, float).reshape(6)
        self.scale = np.ones(6) if scale is None else np.asarray(scale, float).reshape(6)

    def to_sim(self, a_real):
        return (np.asarray(a_real, float) - self.offset) / self.scale

    def to_real(self, a_sim):
        return np.asarray(a_sim, float) * self.scale + self.offset

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["offset"], d["scale"])

    def as_dict(self):
        return {"offset": self.offset.tolist(), "scale": self.scale.tolist()}


@functools.lru_cache(maxsize=1)
def default_kin():
    import sys
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from dice_twin.kin import So101
    return So101(pts_per_link=8)


def tip_pose(q, kin=None):
    """q (N, 6) rad -> fingertip (N, 3) env metres, closing axis x_g (N, 3), z_g (N, 3) (= -pointing direction)."""
    import torch
    from dice_twin.kin import LINKS
    kin = kin or default_kin()
    T = kin.fk(torch.as_tensor(np.asarray(q, float).reshape(-1, 6)))[:, LINKS.index("gripper")].numpy()
    tip = T[:, :3, :3] @ np.asarray(TIP_GRIPPER) + T[:, :3, 3]
    return tip, T[:, :3, 0], T[:, :3, 2]


def _fold90(d):
    return (np.asarray(d) + 90.0) % 180.0 - 90.0


def touch_residuals(a_real, marks_env, align, cal: JointCal, z_touch, kin=None, w_align=1.0, w_vertical=0.0,
                    use_z=True):
    """per touch: fingertip miss (mm, xyz or xy), closing-axis angle to the named env axis ('x' / 'y', folded to
    +-90 deg, times w_align mm/deg) and the gripper's tilt from vertical (2 components, deg x w_vertical)."""
    from ..data.units import lerobot_to_rad
    q = lerobot_to_rad(cal.to_sim(a_real))
    tip, xg, zg = tip_pose(q, kin)
    goal = np.c_[np.asarray(marks_env, float).reshape(-1, 2), np.full(len(q), z_touch)]
    miss = (tip - goal) * 1000.0
    cols = [miss if use_z else miss[:, :2]]
    if w_align:
        phi = np.degrees(np.arctan2(xg[:, 1], xg[:, 0]))
        tgt = np.array([0.0 if a == "x" else 90.0 for a in align])
        has = np.array([a in ("x", "y") for a in align], float)
        cols.append((w_align * has * _fold90(phi - tgt))[:, None])
    if w_vertical:
        cols.append(w_vertical * np.degrees(np.arcsin(np.clip(zg[:, :2], -1, 1))))
    return np.concatenate(cols, 1), miss, tip


def fit_joint_offsets(a_real, marks_env, align=None, z_touch=None, fit_scale=False, kin=None, w_align=1.0,
                      w_vertical=0.0, use_z=True, scale_prior=0.05, iters=60, joints=range(ARM)) -> dict:
    """Least squares (Levenberg-Marquardt, numeric Jacobian) for the per-joint offsets (and scales with fit_scale)
    that put the sim fingertip on the touched marks. a_real (N, 6) LeRobot readings, marks_env (N, 2) env metres,
    align (N,) 'x' / 'y' / None: the axis the closing axis was lined up with at that touch. Scales get a weak prior
    towards 1 (sd scale_prior) so that a joint the touches hardly move cannot run away.
    Returns the JointCal, before / after misses and the parameter standard errors."""
    a_real = np.asarray(a_real, float).reshape(-1, 6)
    n = len(a_real)
    align = list(align) if align is not None else [None] * n
    z_touch = mat_top_z() if z_touch is None else z_touch
    kin = kin or default_kin()
    joints = list(joints)
    k = len(joints)
    npar = k * (2 if fit_scale else 1)

    def cal_of(p):
        off, sc = np.zeros(6), np.ones(6)
        off[joints] = p[:k]
        if fit_scale:
            sc[joints] = 1.0 + p[k:]
        return JointCal(off, sc)

    def res(p):
        r, _, _ = touch_residuals(a_real, marks_env, align, cal_of(p), z_touch, kin, w_align, w_vertical, use_z)
        r = r.ravel()
        if fit_scale:
            r = np.r_[r, p[k:] / scale_prior]
        return r

    p = np.zeros(npar)
    r = res(p)
    cost, lam = float(r @ r), 1e-3
    steps = np.r_[np.full(k, 1e-3), np.full(npar - k, 1e-5)]
    for _ in range(iters):
        J = np.stack([(res(p + np.eye(npar)[i] * steps[i]) - r) / steps[i] for i in range(npar)], 1)
        A, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(10):
            dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            rn = res(p + dp)
            cn = float(rn @ rn)
            if cn < cost:
                p, r, cost, lam, improved = p + dp, rn, cn, max(lam / 3, 1e-9), True
                break
            lam *= 4
        if not improved or np.abs(dp).max() < 1e-7:
            break
    J = np.stack([(res(p + np.eye(npar)[i] * steps[i]) - r) / steps[i] for i in range(npar)], 1)
    dof = max(len(r) - npar, 1)
    cov = np.linalg.pinv(J.T @ J) * (cost / dof)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    cal = cal_of(p)
    _, miss0, tip0 = touch_residuals(a_real, marks_env, align, JointCal(), z_touch, kin, 0, 0)
    _, miss1, tip1 = touch_residuals(a_real, marks_env, align, cal, z_touch, kin, 0, 0)
    dpu = lerobot_deg_per_unit()
    off_sd = np.zeros(6)
    off_sd[joints] = sd[:k]
    return {"cal": cal, "miss_before_mm": miss0, "miss_after_mm": miss1, "tip_before": tip0, "tip_after": tip1,
            "offset_deg": (cal.offset * dpu).tolist(), "offset_sd": off_sd.tolist(),
            "offset_sd_deg": (off_sd * dpu).tolist(), "cost": cost, "z_touch": z_touch}


HOME_Q5 = (-0.2736, -0.6109, -0.0745, 1.5148, -1.6034)     # Workshop SO101_CFG.init_state (spec.robot.home_q)


def touch_targets(xy_env, height_m=0.0, z_mat=None, align=None, cal: JointCal | None = None, kin=None,
                  q_seed=None, restarts=8, iters=120) -> list[dict]:
    """Sim joint targets (one batched IK) that put the fingertip `height_m` above the mat at each xy_env (N, 2),
    gripper pointing straight down and closed. align 'x' / 'y' also lines the closing axis up with that env axis;
    of the two signs the one whose wrist roll is closer to the seed's (home) wins among the exact solutions.
    Returns per target q (6, rad), a_sim (LeRobot), a_real (through cal, if given) and the IK errors."""
    from ..data.units import rad_to_lerobot
    kin = kin or default_kin()
    xy = np.asarray(xy_env, float).reshape(-1, 2)
    n = len(xy)
    z_mat = mat_top_z() if z_mat is None else z_mat
    goal = np.c_[xy, np.full(n, z_mat + height_m)]
    seed = np.asarray(HOME_Q5 if q_seed is None else q_seed, float)[:5]
    if align is None:
        signs = [None]
    else:
        ax = np.array([1.0, 0, 0]) if align == "x" else np.array([0, 1.0, 0])
        signs = [ax, -ax]
    G = np.concatenate([goal] * len(signs))
    GX = None if signs[0] is None else np.concatenate([np.tile(s, (n, 1)) for s in signs])
    q5, m = kin.ik(G, np.tile(UPZ, (len(G), 1)), GX, q_init=np.tile(seed, (len(G), 1, 1)), jaw=JAW_CLOSED_RAD,
                   grip=TIP_GRIPPER, restarts=restarts, iters=iters)
    q5 = q5.numpy().reshape(len(signs), n, 5)
    err = {k: v.numpy().reshape(len(signs), n) for k, v in m.items()}
    exact = (err["pos_err"] < 5e-4) & (err["z_err_deg"] < 0.5) & (err["x_err_deg"] < 0.5)
    score = np.where(exact, 0.0, 1e3) + err["pos_err"] * 1e3 + np.abs(q5[..., 4] - seed[4])
    pick = score.argmin(0)
    out = []
    for i in range(n):
        s = pick[i]
        q = np.r_[q5[s, i], JAW_CLOSED_RAD]
        a_sim = rad_to_lerobot(q).astype(float)
        out.append({"q": q.tolist(), "a_sim": a_sim.tolist(),
                    "a_real": None if cal is None else cal.to_real(a_sim).tolist(),
                    "pos_err_mm": float(err["pos_err"][s, i]) * 1000, "z_err_deg": float(err["z_err_deg"][s, i]),
                    "x_err_deg": float(err["x_err_deg"][s, i]), "limit_margin_deg": float(err["limit_margin_deg"][s, i])})
    return out


def touch_target(xy_env, height_m=0.0, **kw) -> dict:
    """touch_targets for one mark: the sim joint target with the fingertip height_m above the mat at xy_env."""
    return touch_targets([xy_env], height_m, **kw)[0]
