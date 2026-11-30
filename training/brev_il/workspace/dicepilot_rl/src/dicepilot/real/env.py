"""Real SO-ARM101 + cameras behind the loop's backend interface (docs/Real_Arm_Port_Plan_v0.1.md R0 item 1; interface
in dicepilot.runtime.loop_runner).

Units: the loop speaks the sim's LeRobot units (use_degrees=false, arm -100..100, gripper 0..100, mapped to the sim
joints by dicepilot.data.units). The real calibration can put the same number a few degrees elsewhere (plan section
3), so a per-joint fit from the R3 touch test maps between them:
    a_sim = (a_real - offset) / scale,   a_real = a_sim * scale + offset      (configs/calib/joint_offsets_<tag>.json)
Every command goes: loop target (sim units) -> Safety.filter (limits, step cap, floor, box) -> offset map -> clip to the
LeRobot range -> bus write, paced at hz * speed (speed 0.5 = every control tick lasts 2 / 30 s; the policy's steps
are not changed, the arm moves at half speed). A pause longer than stall_s (VLM calls, a look) re-anchors the step
cap at the measured pose. Every command, the safe value, the written value and the events go to commands.jsonl.

Side camera: frames undistorted with the calibrated (K, dist); side_camera() returns the undistorted K and
T_env_cam_opengl (configs/calib/side_K_<tag>.json, side_T_<tag>.json, scripts/deploy/calib_cameras.py).

Arms: LeRobotArm (the real follower; dry_run = read only, nothing written, torque untouched) and FakeArm (no hardware:
a rate-limited servo model, for offline runs of the whole loop). Cameras: OpenCVCam (LeRobot's OpenCV camera) and
FileCam (images from disk). Ground truth for the log comes from the task's layout (the dice placed on taped spots,
scripts/eval/make_real_tasks.py) and is only valid before the first op of a task; success is the user's verdict.
"""
from __future__ import annotations

import glob
import json
import math
import os
import time

import numpy as np

from ..data.units import lerobot_to_rad, rad_to_lerobot
from ..planning import loop as L
from .safety import Safety, SafetyConfig, SafetyStop

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LO = np.array([-100.0, -100, -100, -100, -100, 0])
HI = np.array([100.0, 100, 100, 100, 100, 100])


# ------------------------------------------------------------------------------------------------------- arms
class LeRobotArm:
    """the SO-101 follower over USB serial (LeRobot). Values in the robot's own LeRobot units."""

    def __init__(self, port, robot_id="dp_follower", dry_run=False):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        self.dry_run = dry_run
        self.robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=False,
                                                       disable_torque_on_disconnect=False))
        if not self.robot.calibration:
            raise SystemExit(f"no calibration file for id '{robot_id}' ({self.robot.calibration_fpath}): run lerobot-calibrate")
        if dry_run:
            self.robot.bus.connect()                # port only: no configure, no torque change, no writes
        else:
            self.robot.connect(calibrate=False)     # configure() ends with the torque on
            self.write(self.read())                 # goal = present at once: no jump to a stale goal register

    def read(self):
        v = self.robot.bus.sync_read("Present_Position", num_retry=2)
        return np.array([float(v[j]) for j in JOINTS])

    def write(self, a_real):
        if self.dry_run:
            return
        self.robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, a_real)})

    def close(self):
        # torque stays on (disable_torque_on_disconnect=False): the arm holds its last pose instead of falling
        if self.dry_run:
            self.robot.bus.disconnect(disable_torque=False)
        else:
            self.robot.disconnect()


class FakeArm:
    """no hardware: each joint moves towards its goal at up to vmax (LeRobot units / s), like a position servo."""

    def __init__(self, start, vmax=(120.0, 120, 120, 120, 120, 150)):
        self.q = np.asarray(start, np.float64).copy()
        self.goal = self.q.copy()
        self.vmax = np.asarray(vmax, np.float64)
        self.t = time.perf_counter()
        self.dry_run = False

    def read(self):
        now = time.perf_counter()
        d = np.clip(self.goal - self.q, -self.vmax * (now - self.t), self.vmax * (now - self.t))
        self.q, self.t = self.q + d, now
        return self.q.copy()

    def write(self, a_real):
        self.read()
        self.goal = np.asarray(a_real, np.float64).copy()

    def close(self):
        return None


# ------------------------------------------------------------------------------------------------------- cameras
class OpenCVCam:
    def __init__(self, index_or_path, width=640, height=480, fps=30, fourcc=None):
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
        if isinstance(index_or_path, str) and index_or_path.isdigit():
            index_or_path = int(index_or_path)
        kw = {"fourcc": fourcc} if fourcc else {}
        self.cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=index_or_path, fps=fps, width=width, height=height, **kw))
        self.cam.connect()
        self.size = (width, height)

    def read(self):
        img = np.asarray(self.cam.async_read(timeout_ms=500))
        if (img.shape[1], img.shape[0]) != self.size:
            import cv2
            img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        return img

    def close(self):
        self.cam.disconnect()


class FileCam:
    """images from disk (a file or a glob), cycled; for offline runs."""

    def __init__(self, pattern):
        from PIL import Image
        files = sorted(glob.glob(pattern))
        assert files, f"no image matches {pattern}"
        self.imgs = [np.asarray(Image.open(f).convert("RGB")) for f in files]
        self.i = 0

    def read(self):
        img = self.imgs[self.i % len(self.imgs)]
        self.i += 1
        return img

    def close(self):
        return None


# ------------------------------------------------------------------------------------------------------- calibration
def load_side_calib(K_path, T_path):
    """(K_new, T, undistort(img) -> img) from the calibration files; identity undistortion without dist."""
    kd = json.load(open(K_path))
    K = np.asarray(kd["K"], np.float64)
    dist = np.asarray(kd.get("dist", [0, 0, 0, 0, 0]), np.float64).ravel()
    T = np.asarray(json.load(open(T_path))["T_env_cam_opengl"], np.float64)
    if not np.any(np.abs(dist) > 0):
        return K, T, lambda img: img
    import cv2
    w, h = int(kd["width"]), int(kd["height"])
    K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0.0, (w, h))
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K_new, (w, h), cv2.CV_16SC2)
    return K_new, T, lambda img: cv2.remap(img, m1, m2, cv2.INTER_LINEAR)


def load_offsets(path):
    if not path:
        return np.zeros(6), np.ones(6)
    d = json.load(open(path))
    return np.asarray(d["offset"], np.float64), np.asarray(d.get("scale", [1.0] * 6), np.float64)


# ------------------------------------------------------------------------------------------------------- backend
class RealBackend:
    name = "real"

    def __init__(self, spec, arm, cams, side_K, side_T, joint_offsets=None, speed=0.5, safety=None, log_dir=".",
                 stall_s=0.2, interactive=True):
        self.spec, self.arm, self.cams = spec, arm, cams
        self.K, self.T, self.undistort = load_side_calib(side_K, side_T)
        self.offset, self.scale = load_offsets(joint_offsets)
        self.hz = spec.physics.control_hz
        self.period = 1.0 / (self.hz * speed)
        self.safety = safety or Safety(spec, SafetyConfig())
        self.stall_s, self.interactive = stall_s, interactive
        os.makedirs(log_dir, exist_ok=True)
        self.log = open(os.path.join(log_dir, "commands.jsonl"), "a")
        self.home = rad_to_lerobot(np.asarray(spec.robot.home_q, float)).astype(np.float64)
        self.a_cmd = self.joints()                     # last commanded target (sim units); start = where the arm is
        self.t_last = 0.0
        self.n = 0
        self._truth = None
        self.colours_seen = None

    # ---------------------------------------------------------------------------------------------- units
    def to_sim(self, a_real):
        return (np.asarray(a_real, np.float64) - self.offset) / self.scale

    def to_real(self, a_sim):
        return np.clip(np.asarray(a_sim, np.float64) * self.scale + self.offset, LO, HI)

    # ---------------------------------------------------------------------------------------------- interface
    def q_cmd(self):
        return lerobot_to_rad(self.a_cmd)

    def joints(self):
        return self.to_sim(self.arm.read()).astype(np.float32)

    def observe(self, images=True):
        out = {"state": self.joints()}
        if images:
            out["images"] = {"side": self.undistort(self.cams["side"].read()), "wrist": self.cams["wrist"].read()}
        return out

    def step_rad(self, q6):
        self.step(rad_to_lerobot(np.asarray(q6, np.float64).reshape(6)))

    def step(self, a):
        now = time.perf_counter()
        ref = self.a_cmd
        stalled = self.t_last and now - self.t_last > self.stall_s
        if stalled or not self.t_last:
            ref = self.joints().astype(np.float64)       # after a pause: cap the step from where the arm is
        a_safe, ev = self.safety.filter(np.asarray(a, np.float64).reshape(6), ref)
        if stalled:
            ev = [("stall", round(now - self.t_last, 3))] + ev
            self.safety.counts["stall"] += 1
        wait = self.t_last + self.period - time.perf_counter()
        if self.t_last and 0 < wait and not stalled:
            time.sleep(wait)
        a_real = self.to_real(a_safe)
        self.arm.write(a_real)
        self.t_last = time.perf_counter()
        self.a_cmd = np.asarray(a_safe, np.float64)
        self.n += 1
        self.log.write(json.dumps({"n": self.n, "t": round(self.t_last, 4), "target": np.round(a, 3).tolist(),
                                   "safe": np.round(a_safe, 3).tolist(), "real": np.round(a_real, 3).tolist(),
                                   "ev": ev, "dry": bool(getattr(self.arm, "dry_run", False))}) + "\n")

    def settle(self, q6, tol=2.0, timeout=3.0):
        """wait until the measured joints are within tol (LeRobot units) of q6 (rad); holds the command meanwhile."""
        target = rad_to_lerobot(np.asarray(q6, np.float64).reshape(6))
        t0 = time.perf_counter()
        err = None
        while time.perf_counter() - t0 < timeout:
            err = float(np.abs(self.joints() - target)[:5].max())
            if err < tol or getattr(self.arm, "dry_run", False):
                return err
            time.sleep(0.03)
        return err

    def side_camera(self):
        return self.K, self.T

    def hold(self):
        """measured pose as the goal (torque on): after Ctrl-C or a SafetyStop"""
        a = self.arm.read()
        self.arm.write(a)
        self.a_cmd = self.to_sim(a)

    def go_home(self, seconds=3.0):
        a0 = self.joints().astype(np.float64)
        n = max(2, int(seconds * self.hz))
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.step(a0 + (self.home - a0) * s)
        self.settle(lerobot_to_rad(self.home))

    # ---------------------------------------------------------------------------------------------- task
    def reset_task(self, tk):
        self.go_home()
        self._truth = layout_truth(tk.get("layout_real") or [], self.T)
        if self.interactive:
            print(f"\n[real] task {tk['task_id']}: lay out the dice (spot, colour, top, face towards the side camera):")
            for d in tk.get("layout_real") or []:
                print(f"         spot {d['spot']:>3}  {d['colour']:<8} top {d['top']}  side {d['side']}  yaw {d['yaw']}")
            print(f"[real] instruction: {tk['instruction']}")
            input("[real] Enter when the dice are in place and the arm is clear ")
        self.t_last = 0.0

    def truth(self):
        """the typed layout, only for the first look of a task (the dice have not moved yet)"""
        t, self._truth = self._truth, None
        return t

    def check(self, tk, ctx):
        rep = {"loop_verdict": bool(ctx.get("verdict")), "loop_stop": ctx.get("stop"), "safety": self.safety.summary()}
        if not self.interactive:
            return {"success": False, "judged": False, **rep}
        ans = input(f"[real] {tk['task_id']} finished (loop: stop {ctx.get('stop')}, verdict {ctx.get('verdict')}). "
                    "Success by the rules? [y/n] ").strip().lower()
        note = input("[real] note (what happened, photo file; Enter to skip) ").strip()
        return {"success": ans.startswith("y"), "judged": True, "user": ans, "note": note, **rep}

    def ask(self, question, tk):
        if not self.interactive:
            return L.canonical(tk["task"])
        return input(f"[real] {question} ").strip()

    def close(self):
        for c in self.cams.values():
            c.close()
        self.arm.close()
        self.log.close()


def layout_truth(layout, T):
    """typed layout -> truth rows; "side" = the number on the face towards the side camera (camera position from T)."""
    from ..scene.spec import SceneSpec
    rest_z = SceneSpec().die_rest_z
    cam = np.asarray(T, float)[:3, 3]
    out = []
    for k, d in enumerate(layout):
        x, y, yaw = float(d["x"]), float(d["y"]), float(d["yaw"])
        bearing = math.atan2(cam[1] - y, cam[0] - x)
        heading = max((yaw + 90.0 * j for j in range(4)), key=lambda h: math.cos(math.radians(h) - bearing))
        q = L.quat_from_top_side(int(d["top"]), int(d["side"]), heading)
        out.append({"colour": d["colour"], "top": int(d["top"]), "x": x, "y": y, "z": rest_z,
                    "yaw": (yaw + 45.0) % 90.0 - 45.0, "quat": None if q is None else q.tolist(), "k": k,
                    "spot": d.get("spot")})
    return out


# ------------------------------------------------------------------------------------------------------- CLI helpers
def add_real_args(ap):
    """the real-arm options shared by run_loop.py, look_check.py, touch_test.py and real_skill_trials.py"""
    ap.add_argument("--port_arm", default=None, help="follower serial port (/dev/serial/by-id/...)")
    ap.add_argument("--robot_id", default="dp_follower")
    ap.add_argument("--side_cam", default=None, help="camera index / device path, or an image file / glob (offline)")
    ap.add_argument("--wrist_cam", default=None)
    ap.add_argument("--calib_tag", default=None, help="configs/calib/side_K_<tag>.json + side_T_<tag>.json")
    ap.add_argument("--joint_offsets", default=None, help="configs/calib/joint_offsets_<tag>.json (R3 fit)")
    ap.add_argument("--speed", type=float, default=0.5, help="fraction of the 30 Hz control rate")
    ap.add_argument("--dry_run", action="store_true", help="read only, never write (torque untouched)")
    ap.add_argument("--fake_arm", action="store_true", help="no hardware (FakeArm servo model)")
    ap.add_argument("--no_input", action="store_true", help="no prompts (offline runs); success not judged")
    return ap


def backend_from_args(args, spec, out, root):
    from ..data.units import rad_to_lerobot as _r2l

    def cam(src):
        if src is None:
            raise SystemExit("--side_cam and --wrist_cam are needed")
        return FileCam(src) if (os.path.isfile(src) or any(c in src for c in "*?")) else OpenCVCam(src)
    if not args.calib_tag:
        raise SystemExit("--calib_tag is needed (configs/calib/side_K_<tag>.json, side_T_<tag>.json)")
    cams = {"side": cam(args.side_cam), "wrist": cam(args.wrist_cam)}
    if args.fake_arm:
        arm = FakeArm(_r2l(np.asarray(spec.robot.home_q, float)))
    else:
        if not args.port_arm:
            raise SystemExit("--port_arm is needed (or --fake_arm)")
        arm = LeRobotArm(args.port_arm, args.robot_id, dry_run=args.dry_run)
    cdir = os.path.join(root, "configs", "calib")
    return RealBackend(spec, arm, cams, os.path.join(cdir, f"side_K_{args.calib_tag}.json"),
                       os.path.join(cdir, f"side_T_{args.calib_tag}.json"), joint_offsets=args.joint_offsets,
                       speed=args.speed, log_dir=out, interactive=not args.no_input)


__all__ = ["RealBackend", "LeRobotArm", "FakeArm", "OpenCVCam", "FileCam", "SafetyStop", "layout_truth", "add_real_args", "backend_from_args"]
