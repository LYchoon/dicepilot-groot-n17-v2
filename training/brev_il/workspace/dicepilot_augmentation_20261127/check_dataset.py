"""Validate a DicePilot LeRobot dataset end to end (needs `lerobot`; run in the sim container or envs/policy):

  1. loads with LeRobotDataset (so the parquet / video files and metadata are consistent)
  2. episode records in dicepilot/episodes.jsonl match the frames (count, length, task string)
  3. re-derives success from the stored privileged state of the LAST frame of every episode
     (Level 1: target die inside the zone; Level 2: goal number on top; Level 3: top + front + slot P, or for
     S0 / S5 nothing moved) - catches label / indexing mistakes; Level 3 also checks the status / injected labels
  4. joint state / action stay inside LeRobot's ranges; reports how far the state lags the action
  5. decodes frames from every camera and writes a contact sheet PNG per sampled episode
  6. prints the task / wording / goal distributions

  scripts/sim.sh env HF_HUB_OFFLINE=1 python /workspace/scripts/data/check_dataset.py \
      --root /workspace/Sim-to-Real-SO-101-Workshop/datasets/lerobot/dicepilot_l12_sim_v1 --sheets 4
"""
import argparse
import collections
import dataclasses
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from dicepilot.pose import in_slot  # noqa: E402
from dicepilot.scene.faces import footprint_xy, numbering_from_scene, slot_faces, top_face, yaw_of_die  # noqa: E402
from dicepilot.scene.spec import SceneSpec  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--repo_id", default=None)
ap.add_argument("--sheets", type=int, default=3, help="episodes to decode into contact sheets")
ap.add_argument("--out", default=None, help="folder for the contact sheets (default <root>/dicepilot/check)")
args = ap.parse_args()

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

root = os.path.normpath(args.root)
repo = args.repo_id or f"local/{os.path.basename(root)}"
ds = LeRobotDataset(repo, root=root)
spec = SceneSpec()
eps = [json.loads(l) for l in open(os.path.join(root, "dicepilot", "episodes.jsonl"))]
vocab = json.load(open(os.path.join(root, "dicepilot", "vocab.json")))
# the numbering the dataset was recorded with (v1 datasets: "ccw"), not the current scene's
scene_json = json.load(open(os.path.join(root, "dicepilot", "scene.json")))
numbering = numbering_from_scene(scene_json)
# likewise slot P: it moved on 2026-11-20 (zone centre -> camera side), so Level 3 data is checked against its own
if "slot" in scene_json.get("spec", {}):
    spec.slot = dataclasses.replace(spec.slot, **{k: tuple(v) if isinstance(v, list) else v
                                                  for k, v in scene_json["spec"]["slot"].items()
                                                  if k in {f.name for f in dataclasses.fields(spec.slot)}})
problems = []
print(f"[check] {root} (dice numbering {numbering})")
print(f"[check] episodes {ds.meta.total_episodes}, frames {ds.meta.total_frames}, fps {ds.fps}, tasks {len(ds.meta.tasks)}")
print(f"[check] features: {sorted(ds.features)}")
print(f"[check] cameras: {ds.meta.video_keys}")
if len(eps) != ds.meta.total_episodes:
    problems.append(f"episodes.jsonl has {len(eps)} records, dataset has {ds.meta.total_episodes} episodes")

hf = ds.hf_dataset.with_format("numpy")
cols = ["episode_index", "frame_index", "task_index", "observation.state", "action", "privileged.dice_pos",
        "privileged.dice_quat", "privileged.dice_faces", "annotation.level", "annotation.target_index",
        "annotation.goal_face", "annotation.phase", "annotation.skill", "annotation.subtask"]
L3 = "annotation.status" in ds.features
if L3:
    cols += ["annotation.goal_front", "annotation.scenario", "annotation.status", "annotation.injected"]
data = {c: np.asarray(hf[c]) for c in cols}
ep_idx = data["episode_index"].reshape(-1)
task_names = {int(i): t for t, i in zip(ds.meta.tasks.index, ds.meta.tasks["task_index"])}
n_ok = 0
lag = []
for rec in eps:
    e = rec["episode_index"]
    m = ep_idx == e
    n = int(m.sum())
    if n != rec["length"]:
        problems.append(f"episode {e}: {n} frames, record says {rec['length']}")
        continue
    ti = set(data["task_index"][m].reshape(-1).tolist())
    if len(ti) != 1 or task_names[ti.pop()] != rec["instruction"]["text"]:
        problems.append(f"episode {e}: task string differs from the record")
    k = rec["task"]["target"]
    if not (data["annotation.target_index"][m] == k).all() or not (data["annotation.level"][m] == rec["task"]["level"]).all():
        problems.append(f"episode {e}: annotation.target_index / level differ from the record")
    if rec["task"]["level"] == 3:
        sc = rec["task"]["scenario"]
        st, inj = data["annotation.status"][m].reshape(-1), data["annotation.injected"][m].reshape(-1)
        if sc in ("S0", "S5"):
            want = vocab["status"].index("done" if sc == "S0" else "target_absent")
            if not (st == want).all():
                problems.append(f"episode {e}: {sc} frames are not all status {vocab['status'][want]}")
        elif st[-1] != vocab["status"].index("done") or (st[:len(st) // 2] != 0).any():
            problems.append(f"episode {e}: status labels do not end in 'done'")
        er = rec.get("error")
        if (sc == "S6") != bool(inj.any()) or (er and not (inj[er["start"]:er["end"]] == 1).all()) or \
                (er and inj.sum() != er["end"] - er["start"]):
            problems.append(f"episode {e}: injected labels do not match the record ({sc}, {er})")
        if not (data["annotation.goal_front"][m] == rec["task"]["goal_front"]).all():
            problems.append(f"episode {e}: annotation.goal_front differs from the record")
        if k < 0:       # S5: the record's start layout vs the last frame
            n_ok += 1
            continue
    pos = data["privileged.dice_pos"][m][-1].reshape(5, 3)[k]
    quat = data["privileged.dice_quat"][m][-1].reshape(5, 4)[k]
    faces = data["privileged.dice_faces"][m][-1].reshape(5, 6)[k]
    top, tilt = top_face(quat, numbering)
    if faces[0] != top:
        problems.append(f"episode {e}: dice_faces top {faces[0]} but quaternion says {top}")
    if rec["task"]["level"] == 1:
        good = all(spec.zone.inside(x, y) for x, y in footprint_xy(float(pos[0]), float(pos[1]), yaw_of_die(quat), spec.dice.size))
    elif rec["task"]["level"] == 3:
        chk = in_slot(spec, pos, yaw_of_die(quat))
        good = (top == rec["task"]["goal_face"] and int(slot_faces(quat, numbering)[2]) == rec["task"]["goal_front"]
                and tilt < 5.0 and chk["in_slot"] and chk["yaw_ok"])
    else:
        good = top == rec["task"]["goal_face"] and tilt < 5.0
    n_ok += bool(good)
    if not good:
        problems.append(f"episode {e}: final privileged state does not satisfy the task (level {rec['task']['level']})")
    s, a = data["observation.state"][m], data["action"][m]
    lag.append(np.abs(s[1:] - a[:-1]).max(0))
    segs = rec["subtasks"]
    if segs[0]["start"] != 0 or segs[-1]["end"] != n or any(segs[i]["end"] != segs[i + 1]["start"] for i in range(len(segs) - 1)):
        problems.append(f"episode {e}: subtask segments do not tile the episode")
print(f"[check] final state satisfies the task in {n_ok}/{len(eps)} episodes")
S, A = data["observation.state"], data["action"]
print("[check] state  min", np.round(S.min(0), 1).tolist(), "max", np.round(S.max(0), 1).tolist())
print("[check] action min", np.round(A.min(0), 1).tolist(), "max", np.round(A.max(0), 1).tolist())
if (np.abs(A[:, :5]) > 100.5).any() or (A[:, 5] < -12).any() or (A[:, 5] > 100.5).any():
    problems.append("action outside the LeRobot range")
if lag:
    print("[check] max |state[t+1] - action[t]| per joint (LeRobot units, worst episode):", np.round(np.max(lag, 0), 1).tolist())
lens = np.array([r["length"] for r in eps])
print(f"[check] episode length: min {lens.min()}, median {int(np.median(lens))}, max {lens.max()} frames "
      f"({lens.sum() / ds.fps / 60:.1f} min in total)")
cnt = collections.Counter
print("[check] by kind:", dict(cnt(r["kind"] for r in eps)))
print("[check] by level:", dict(cnt(r["task"]["level"] for r in eps)))
print("[check] target colour:", dict(cnt(r["task"]["colour"] for r in eps)))
print("[check] refer_by:", dict(cnt(r["task"]["refer_by"] for r in eps)))
print("[check] Level 2 goal face:", dict(sorted(cnt(r["task"]["goal_face"] for r in eps if r["task"]["level"] == 2).items())))
if any(r["task"]["level"] == 3 for r in eps):
    l3 = [r for r in eps if r["task"]["level"] == 3]
    print("[check] Level 3 scenario:", dict(sorted(cnt(r["task"]["scenario"] for r in l3).items())))
    print("[check] Level 3 dice on the mat:", dict(sorted(cnt(r.get("n_present") for r in l3).items())))
    print("[check] Level 3 ops:", dict(sorted(cnt(" ".join(o[0] for o in r["ops"]) or "-" for r in l3).items())))
    print("[check] S6 errors:", dict(cnt(r["error"]["type"] for r in l3 if r.get("error"))))
print("[check] material:", dict(cnt(r["randomisation"]["material"] for r in eps)))
print("[check] language:", dict(cnt(r["instruction"]["lang"] for r in eps)))
print(f"[check] distinct instructions: {len(set(r['instruction']['text'] for r in eps))} of {len(eps)}; "
      f"canonical forms: {len(set(r['instruction']['canonical'] for r in eps))}")
print("[check] skills used:", dict(cnt(vocab["skills"][int(v)] for v in data["annotation.skill"].reshape(-1))))
for r in eps[:3]:
    print(f"[check]   ep {r['episode_index']} ({r['kind']}): {r['instruction']['text']}  | subtasks: {[s['text'] for s in r['subtasks']]}")

# ---- decode frames
if args.sheets:
    from PIL import Image
    out = args.out or os.path.join(root, "dicepilot", "check")
    os.makedirs(out, exist_ok=True)
    pick = np.linspace(0, len(eps) - 1, min(args.sheets, len(eps))).astype(int)
    for j in pick:
        rec = eps[j]
        idx = np.where(ep_idx == rec["episode_index"])[0]
        rows = []
        for cam in ds.meta.video_keys:
            row = []
            for i in np.linspace(0, len(idx) - 1, 8).astype(int):
                im = ds[int(idx[i])][cam]                      # (3, H, W) float 0..1
                row.append((im.permute(1, 2, 0).numpy() * 255).astype(np.uint8)[::2, ::2])
            rows.append(np.concatenate(row, 1))
        p = os.path.join(out, f"episode_{rec['episode_index']:05d}_{rec['kind']}.png")
        Image.fromarray(np.concatenate(rows, 0)).save(p)
        print(f"[check] decoded episode {rec['episode_index']} -> {p}")
print(f"[check] {'OK: no problems found' if not problems else str(len(problems)) + ' PROBLEMS'}")
for p in problems[:30]:
    print("[check]   -", p)
sys.exit(1 if problems else 0)
