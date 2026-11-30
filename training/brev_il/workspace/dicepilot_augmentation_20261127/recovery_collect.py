"""Collect expert-only recovery demonstrations after frozen BC15000 failures."""
import argparse
from collections import Counter, deque
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import shutil
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--kind", choices=["l1", "l2", "cw", "ccw", "s1", "s2", "s4"], required=True)
parser.add_argument("--episodes", type=int, default=2)
parser.add_argument("--attempts", type=int, default=20)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--root", required=True)
parser.add_argument("--min-prefix", type=int, default=600)
parser.add_argument("--stall-window", type=int, default=90)
parser.add_argument("--timeout", type=int, default=1500)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import av
import numpy as np
import torch
from dicepilot.data.recorder import DemoWriter, EpisodeBuffer, vocab
from dicepilot.data.units import rad_to_lerobot
from dicepilot.expert.skills import Expert, PHASES, SKILLS, PHASE_SKILL
from dicepilot.prompts import CANON_TARGET
from dicepilot.scene.env import DicePilotEnv
from dicepilot.scene.faces import top_face
from dicepilot.tasks import yaw_change
from dicepilot.scene.lab_scene import DicePilotScene
from dicepilot.scene.spec import SceneSpec

torch.set_num_threads(4)
root = Path(args.root)
root.mkdir(parents=True, exist_ok=True)
collector_bytes = Path(__file__).read_bytes()
collector_sha = hashlib.sha256(collector_bytes).hexdigest()
versions = Path("/aug/recovery/source_versions")
versions.mkdir(parents=True, exist_ok=True)
(versions / (collector_sha + ".py")).write_bytes(collector_bytes)
archive = root / "attempts"
archive.mkdir(exist_ok=True)
spec = SceneSpec()
scene = DicePilotScene(spec, num_envs=1, n_dice=5, cams=["side", "wrist"],
                       device=args.device, materials="wood")
env = DicePilotEnv(scene, seed=args.seed, lang="mix", randomize=True)
expert = Expert(scene)
hz = spec.physics.control_hz
assert hz == 30
cams = {c: (spec.cameras[c].height, spec.cameras[c].width) for c in scene.cam_names}
dataset_info = root / "dataset/meta/info.json"
if dataset_info.exists() and json.loads(dataset_info.read_text())["total_episodes"] == 0:
    (root / "dataset").rename(root / ("empty_dataset_" + str(time.time_ns())))
writer = DemoWriter(str(root / "dataset"), "local/recovery_" + args.kind, hz, cams,
                    vocab(PHASES, SKILLS, PHASE_SKILL, spec.dice.numbering),
                    {"spec": spec.to_dict(), "cameras": {c: scene.camera_info(c) for c in cams}})
seen = {r["layout"] for r in json.loads(Path("/data_index.json").read_text())}
for metadata in Path("/aug").glob("*/dicepilot/episodes.jsonl"):
    for rec in map(json.loads, metadata.read_text().splitlines()):
        seen.add(hashlib.sha256(np.around(np.asarray(rec["layout"], dtype="<f8"), 6).tobytes()).hexdigest())
for metadata in Path("/aug/recovery").rglob("dataset/dicepilot/episodes.jsonl"):
    for rec in map(json.loads, metadata.read_text().splitlines()):
        seen.add(rec["layout_hash"])
connection = Client("/aug/recovery/policy.sock", family="AF_UNIX", authkey=b"dicepilot-recovery-local")
counts = Counter()
kept = 0
started = time.time()
rng = np.random.default_rng(args.seed)
checkpoint_sha = next(line.split()[0] for line in
                      Path("/rl/bc15000/hf-export/SHA256SUMS").read_text().splitlines()
                      if line.split()[-1] == "bc-15000.safetensors")


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def snapshot(obs):
    result = {k: obs[k][0].tolist() for k in
              ["state", "state_rad", "dice_pos", "dice_quat", "ee_pos", "dice_faces"]}
    result["dice_velocity"] = scene.die_vel().cpu().numpy()[0].tolist()
    result["dice_angular_velocity"] = scene.die_ang_vel().cpu().numpy()[0].tolist()
    return result


def save_attempt(folder, prefix, suffix, metadata):
    folder.mkdir()
    arrays = {}
    for source, buf in [("policy", prefix), ("expert", suffix)]:
        for key in ["state", "action", "dice_pos", "dice_quat", "dice_faces", "ee"]:
            arrays[source + "_" + key] = np.asarray(getattr(buf, key))
    np.savez_compressed(folder / "trajectory.npz", **arrays)
    for camera in cams:
        with av.open(str(folder / (camera + ".mp4")), "w") as video:
            stream = video.add_stream("libx264", rate=hz)
            stream.width, stream.height = 640, 480
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "23", "preset": "fast"}
            for frame in prefix.images[camera] + suffix.images[camera]:
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
    (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=jsonable))


def run_expert(trajectory, buffer, op):
    for tick in range(round(trajectory.duration * hz)):
        name, q = trajectory.sample((tick + 1) / hz)
        command = q.numpy()
        obs = env.observe()
        phase = expert.phase_label(name, op)
        buffer.add(obs, 0, rad_to_lerobot(command)[0], phase, env.instructions[0]["text"],
                   status=int(phase == "rest"))
        env.step_rad(command)
    expert.commit(trajectory)


def initially_feasible():
    """Check the first expert operation without stepping or changing the task."""
    task = env.tasks[0]
    expert.reset_cmd(env.observe(images=False)["state_rad"])
    p, q = expert.dice_state()
    target = np.array([task.target])
    if task.level == 1:
        _, info = expert.plan_place(p, q, target, [task.place_xy], seed=args.seed)
        return bool(info["feasible"][0])
    if task.turn_deg is not None:
        ops, left, dest = [("PP", task.turn_deg)], [1], None
    elif task.level == 2:
        ops, left = expert.choose_flip(p, q, target, [task.goal_face])
        dest = None
    else:
        ops, left, dest = expert.choose_pose(p, q, target, [task.goal_face], [task.goal_front], [task.slot_xy])
    if left[0] < 0 or ops[0] is None:
        return False
    _, info = expert.plan_flip_round(p, q, target, ops, dest)
    return bool(info[0]["feasible"])


def recover(buffer):
    task = env.tasks[0]
    # Planning starts at the measured arm pose, with the simulator left untouched.
    expert.reset_cmd(env.observe(images=False)["state_rad"])
    for iteration in range(7):
        current = env.observe(images=False)
        p, q = expert.dice_state()
        target = np.array([task.target])
        top, tilt = top_face(q[0, task.target])
        if abs(p[0, task.target, 2] - (spec.surface_z + spec.dice.size / 2)) > 0.012 or tilt > 8:
            return "unsupported_airborne_or_tilted"
        report = env.check(0)
        if not report.get("others_ok", True):
            return "others_damaged"
        if report["success"]:
            break
        if task.level == 1:
            tr, info = expert.plan_place(p, q, target, [task.place_xy], seed=args.seed + iteration)
            if not info["feasible"][0]:
                return "unfeasible_place_" + str(info["pre_class"][0])
            op = None
        else:
            if task.turn_deg is not None:
                # Restore the original top before correcting yaw relative to the original reset.
                ops, left = expert.choose_flip(p, q, target, [task.goal_face])
                if ops[0] is None and left[0] == 0:
                    completed = yaw_change(env.quat0[0][task.target], q[0, task.target])
                    remaining = (task.turn_deg - completed + 180) % 360 - 180
                    ops = [("PP", remaining)]
                destination = None
            elif task.level == 2:
                ops, left = expert.choose_flip(p, q, target, [task.goal_face])
                destination = None
            else:
                ops, left, destination = expert.choose_pose(
                    p, q, target, [task.goal_face], [task.goal_front], [task.slot_xy])
            if left[0] < 0:
                return "unfeasible_next_operation"
            if ops[0] is None:
                break
            tr, info = expert.plan_flip_round(p, q, target, ops, destination)
            if not info[0]["feasible"]:
                return "unfeasible_" + info[0]["why"]
            op = ops[0][0]
        run_expert(tr, buffer, op)
        if task.level == 1:
            break
    home = expert.hold("rest", 0)
    expert.add_home(home, [0])
    run_expert(home, buffer, None)
    return "success" if env.check(0)["success"] else "expert_final_failure"


for attempt in range(args.attempts):
    if Path("/aug/recovery/PAUSE").exists():
        break
    if kept >= args.episodes:
        break
    if shutil.disk_usage(root).free < 50 * 1024 ** 3:
        raise RuntimeError("Less than 50 GiB free for recovery archives")
    level = 1 if args.kind == "l1" else 3 if args.kind.startswith("s") else 2
    kwargs = {"scenario": args.kind.upper(), "n_present": int(rng.choice([1, 2, 3, 5]))} if level == 3 else {}
    env.reset(level, **kwargs)
    task = env.tasks[0]
    if args.kind in ("cw", "ccw"):
        task.goal_face = task.start_top
        task.turn_deg = -90.0 if args.kind == "cw" else 90.0
        target_phrase = CANON_TARGET[task.refer_by].format(c=task.colour, n=task.start_top)
        text = f"Turn {target_phrase} a quarter turn {'clockwise' if task.turn_deg < 0 else 'counter-clockwise'}."
        env.instructions[0] = {"text": text, "canonical": text, "lang": "en", "split": "train",
                               "template": "en/turn/canonical", "target_phrase": target_phrase, "bank": env.prompts.version}
    digest = hashlib.sha256(np.around(np.asarray(env.layouts[0], dtype="<f8"), 6).tobytes()).hexdigest()
    counts["sampled"] += 1
    if int(digest[:12], 16) % 100 >= 80 or digest in seen:
        counts["excluded_layout"] += 1
        with (root / "excluded_layouts.jsonl").open("a") as output:
            output.write(json.dumps({"seed": args.seed, "attempt": attempt, "layout_hash": digest}) + "\n")
        continue
    seen.add(digest)
    before_precheck = snapshot(env.observe(images=False))
    if not initially_feasible():
        counts["initial_expert_infeasible"] += 1
        with (root / "excluded_layouts.jsonl").open("a") as output:
            output.write(json.dumps({"seed": args.seed, "attempt": attempt, "layout_hash": digest,
                                     "reason": "initial_expert_infeasible"}) + "\n")
        continue
    assert before_precheck == snapshot(env.observe(images=False))
    with (root / "events.jsonl").open("a") as output:
        output.write(json.dumps({"event": "policy_start", "seed": args.seed, "attempt": attempt,
                                 "layout_hash": digest, "time": time.time()}) + "\n")
    connection.send({"method": "seed", "seed": args.seed + attempt})
    connection.recv()
    prefix, suffix = EpisodeBuffer(cams), EpisodeBuffer(cams)
    initial = env.observe()
    initial_snapshot = snapshot(initial)
    for camera in cams:
        if initial["images"][camera].std() < 2:
            raise RuntimeError("Blank camera " + camera)
    history = deque(maxlen=args.stall_window + 1)
    reports = []
    reason = "timeout"
    for chunk in range((args.timeout + 7) // 8):
        obs = env.observe()
        connection.send({"method": "action", "state": obs["state"][0],
                         "side": obs["images"]["side"][0], "wrist": obs["images"]["wrist"][0],
                         "task": env.instructions[0]["text"]})
        commands = connection.recv()
        for command in commands:
            obs = env.observe()
            prefix.add(obs, 0, command, "idle", env.instructions[0]["text"])
            env.step(command[None])
            state = env.observe(images=False)
            history.append(np.r_[state["dice_pos"][0, task.target], state["dice_quat"][0, task.target]])
            if env.check(0).get("others_max_move_mm", 0) > 2.0:
                reason = "non_target_displacement_2mm"
                break
            if len(prefix) >= args.timeout:
                break
        report = env.check(0)
        reports.append({"frame": len(prefix), "report": report})
        if report["success"]:
            reason = "policy_success"
            break
        if reason == "non_target_displacement_2mm":
            break
        if len(prefix) >= args.min_prefix and len(prefix) < args.timeout and len(history) == history.maxlen:
            poses = np.asarray(history)
            motion = np.linalg.norm(poses[:, :3] - poses[0, :3], axis=-1).max()
            quaternions = poses[:, 3:] / np.linalg.norm(poses[:, 3:], axis=-1, keepdims=True)
            angular_motion = np.degrees(2 * np.arccos(np.abs(quaternions @ quaternions[0]).clip(0, 1))).max()
            goal_met = all(report.get(key, True) for key in
                           ["in_zone", "face_ok", "front_ok", "in_slot", "yaw_ok", "turn_ok", "on_mat"])
            if motion < 0.003 and angular_motion < 5 and not goal_met:
                reason = "target_stagnation_3mm_5deg_3s"
                break
        if len(prefix) >= args.timeout:
            break
    intervention = env.observe()
    metadata = {"policy": "bc15000", "policy_checkpoint_sha256": checkpoint_sha,
                "collector_sha256": collector_sha, "scene_seed": args.seed, "attempt_index": attempt,
                "policy_seed": args.seed + attempt, "task": task.to_dict(),
                "instruction": env.instructions[0], "layout": env.layouts[0], "layout_hash": digest,
                "randomisation": env.dr[0], "initial_state": initial_snapshot,
                "intervention_state": snapshot(intervention), "reason": reason,
                "intervention_index": len(prefix), "intervention_seconds": len(prefix) / hz,
                "failure_components": [key for key, value in reports[-1]["report"].items()
                                       if value is False and key != "success"],
                "prefix_reports": reports, "thresholds": {"min_prefix": args.min_prefix,
                "stall_window": args.stall_window, "stall_distance_m": 0.003, "stall_angle_deg": 5,
                "non_target_displacement_m": 0.002, "timeout": args.timeout}}
    counts[reason] += 1
    try:
        outcome = "policy_success" if reason == "policy_success" else recover(suffix)
    except (ValueError, RuntimeError) as error:
        outcome = "expert_exception_" + type(error).__name__
        metadata["expert_error"] = str(error)
    counts[outcome] += int(outcome != reason)
    metadata.update(outcome=outcome, expert_frames=len(suffix), final_report=env.check(0),
                    control_source=[{"source": "bc15000", "start": 0, "end": len(prefix)},
                                    {"source": "expert", "start": len(prefix), "end": len(prefix) + len(suffix)}])
    folder = archive / f"seed{args.seed}_attempt{attempt:05d}"
    if outcome == "success":
        metadata["expert_first_state"] = suffix.state[0].tolist()
        metadata["expert_first_action"] = suffix.action[0].tolist()
        assert np.allclose(suffix.state[0], intervention["state"][0])
        rec = {"kind": args.kind, "recovery": True, "layout": env.layouts[0], "layout_hash": digest,
               "train_eligible": True, "report": env.check(0), "randomisation": env.dr[0],
               "ops": [], "plan": {}, "prefix_path": str(folder),
               "intervention_index": len(prefix), "intervention_reason": reason,
               "policy_source": "bc15000", "policy_checkpoint_sha256": checkpoint_sha,
               "collector_sha256": collector_sha,
               "expert_first_state": suffix.state[0].tolist(),
               "dataset_control_source": "expert_only"}
        metadata["planned_dataset_episode"] = writer.num_episodes
    save_attempt(folder, prefix, suffix, metadata)
    if outcome == "success":
        metadata["dataset_episode"] = writer.add_episode(suffix, task, env.instructions[0], rec)
        kept += 1
        writer.checkpoint()
        temporary = folder / "metadata.tmp"
        temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=jsonable))
        temporary.replace(folder / "metadata.json")
    with (root / "events.jsonl").open("a") as output:
        output.write(json.dumps({"event": "completed", "seed": args.seed, "attempt": attempt,
                                 "outcome": outcome, "time": time.time()}) + "\n")
    summary = {"kind": args.kind, "kept": kept, "counts": dict(counts),
               "wall_seconds": time.time() - started}
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
writer.close()
connection.close()
(root / "summary.json").write_text(json.dumps(
    {"kind": args.kind, "kept": kept, "counts": dict(counts), "wall_seconds": time.time() - started}, indent=2))
import os
os._exit(0)

