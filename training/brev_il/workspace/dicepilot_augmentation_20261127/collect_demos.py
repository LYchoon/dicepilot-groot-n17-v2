"""Collect Level 1 / 2 / 3 demonstrations with the scripted IK expert in the canonical DicePilot scene and write
them as a LeRobot dataset (see src/dicepilot/data/recorder.py for the schema and docs/Data_Collection.md).

Every batch runs --num_envs episodes side by side: sample a task + layout per env (resampled until the expert has a
feasible plan), run the expert at 30 Hz while recording RGB views, joint state, joint-target action and labels,
then keep only the episodes that pass the physical success check. Failed attempts are logged, not saved.

Batches are homogeneous: Level 1 (one pick-place), Level 2 with one op (a side face comes up with one tilt-release)
or Level 2 with two ops (bottom face, or a face in the wrist-roll dead zone), or one Level 3 scenario kind
(S0 S1 S2 S4 S5 S6: put the die in slot P with a given top and front face; docs/Pose_Scenarios_Data_Plan_v0.1.md).
--mix sets their shares; Level 3 batches draw the number of dice on the mat from --n_present (scenario S3).

  ... --mix S1:0.30,S2:0.25,S4:0.15,S6:0.15,S0:0.075,S5:0.075 --n_present 1:0.2,2:0.2,3:0.3,5:0.3   # Level 3

  scripts/sim.sh env HF_HUB_OFFLINE=1 timeout 30000 python /workspace/scripts/data/collect_demos.py --headless \
      --device cpu --episodes 200 --mix 1:0.5,2a:0.35,2b:0.15 --materials wood --seed 1 \
      --root /workspace/Sim-to-Real-SO-101-Workshop/datasets/lerobot/dicepilot_l12_sim_v1_wood
  ... --no_cameras --num_envs 8 --materials mixed --episodes 96   # expert success statistics only (no rendering)

Rendered runs use ONE env per process (clean frames, about 75 kept episodes per hour); run a second process in the
other container for the plastic dice and merge with scripts/data/merge_datasets.py. A run can be repeated with the
same --root to append (use a new --seed).
"""
import hashlib
from pathlib import Path
import argparse
import json
import math
import os
import sys
import time
import traceback

sys.stdout.reconfigure(line_buffering=True)
from isaaclab.app import AppLauncher  # noqa: E402

WS = "/workspace/Sim-to-Real-SO-101-Workshop"
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=f"{WS}/datasets/lerobot/dicepilot_l12_sim_v1")
ap.add_argument("--repo_id", default=None, help="default: local/<folder name of --root>")
ap.add_argument("--episodes", type=int, default=16, help="stop after this many KEPT episodes (this run)")
ap.add_argument("--max_batches", type=int, default=10000)
ap.add_argument("--num_envs", type=int, default=1, help="with cameras keep this at 1 (see --allow_multi_env_render)")
ap.add_argument("--allow_multi_env_render", action="store_true",
                help="record more than one env per process although envs >= 1 then show denoiser blotches on the mat "
                     "(the renderer samples the strip lights of all lightboxes); for throughput run several "
                     "single-env processes instead")
ap.add_argument("--n_dice", type=int, default=5)
ap.add_argument("--cams", default="side,wrist", help="real set-up (confirmed 2026-11-21): one wrist + one side camera on the robot's left; add top only for analysis")
ap.add_argument("--mix", default="1:0.5,2a:0.35,2b:0.15",
                help="batch kinds and weights: 1 | 2a (one op) | 2b (two ops) | r (rotate only: pick, quarter turn, put "
                     "down) | Level 3 scenario kinds S0 S1 S2 S4 S5 S6")
ap.add_argument("--n_present", default="5:1", help="Level 3: dice on the mat per batch and weights, e.g. "
                                                    "1:0.2,2:0.2,3:0.3,5:0.3 (at most --n_dice)")
ap.add_argument("--errors", default="wrong_turn:0.3,miss_place:0.3,slip:0.2,wrong_flip:0.2",
                help="S6: injected error types and weights (wrong_flip only where one flip is needed)")
ap.add_argument("--max_ops", type=int, default=7, help="Level 3: ops per episode before giving up")
ap.add_argument("--t_idle", type=float, default=2.0, help="S0 / S5: seconds the arm stays at home")
ap.add_argument("--materials", default="wood", help="wood | plastic | mixed (alternating envs; one env = wood)")
ap.add_argument("--lang", default="en", help="en | zh | mix")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no_randomize", action="store_true", help="no light / camera / physics / start-pose randomisation")
ap.add_argument("--no_dataset", action="store_true", help="run the expert and the success check only")
ap.add_argument("--no_cameras", action="store_true", help="no rendering (implies --no_dataset)")
ap.add_argument("--resample", type=int, default=6, help="max task resampling rounds per batch")
ap.add_argument("--rot_turns", default="90,-90",
                help="rotate-only kind r: the turn directions drawn from (deg). '-90' records clockwise only: the rotate policy failed only on clockwise scenes whose release roll lay outside its training range (docs/Scene_v2_Changes.md, 2026-11-21)")
ap.add_argument("--sheets", type=int, default=4, help="contact-sheet PNGs for the first N kept and N failed episodes")
ap.add_argument("--log", default=f"{WS}/outputs/dicepilot_data")
ap.add_argument("--tag", default="")
ap.add_argument("--die_shape", default="spec", choices=["spec", "cube"],
                help="cube: the v1 sharp 30 mm cube and v1 colours under the current code, for A/B checks of the expert")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if args.no_cameras:
    args.no_dataset = True
else:
    args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from dicepilot import pose  # noqa: E402
from dicepilot.data.recorder import DemoWriter, EpisodeBuffer, vocab  # noqa: E402
from dicepilot.data.units import rad_to_lerobot  # noqa: E402
from dicepilot.expert.skills import PHASE_SKILL, PHASES, PPS_MOVE_DEG, SKILLS, Expert  # noqa: E402
from dicepilot.prompts import CANON_TARGET  # noqa: E402
from dicepilot.tasks import in_reach  # noqa: E402
from dicepilot.scene.env import DicePilotEnv  # noqa: E402
from dicepilot.scene.faces import top_face  # noqa: E402
from dicepilot.scene.lab_scene import DicePilotScene  # noqa: E402
from dicepilot.scene.spec import SceneSpec  # noqa: E402

torch.set_num_threads(8)
KINDS = {"1": (1, 1), "2a": (2, 1), "2b": (2, 2), "r": (2, 1)}     # kind -> (layout level, number of ops)
POSE_KINDS = set(pose.EPISODE_KINDS)                                # Level 3: ops are planned round by round


def weights(text):
    """"a:0.5,b:0.5" -> {"a": 0.5, "b": 0.5}"""
    return {k.split(":")[0]: float(k.split(":")[1]) for k in text.split(",") if k}


def steer_turn(env, envs, turns):
    """rotate-only episode: pick the die, turn it a quarter about the vertical axis, put it down at the flip
    station. The top face stays, so goal_face = start_top; the instruction is the skill command itself.
    turns[e] is drawn once per batch and kept when a layout is resampled, so both directions stay equally
    frequent even if one of them is infeasible more often."""
    for e in envs:
        task = env.tasks[e]
        task.goal_face = task.start_top
        task.turn_deg = float(turns[e])
        t = CANON_TARGET[task.refer_by].format(c=task.colour, n=task.start_top)
        text = f"Turn {t} a quarter turn {'counter-clockwise' if task.turn_deg > 0 else 'clockwise'}."
        env.instructions[e] = {"text": text, "canonical": text, "lang": "en", "split": "train",
                               "template": "en/turn/canonical", "target_phrase": f"en/{task.refer_by}/canonical",
                               "bank": env.prompts.version}


def subtask_text(env, task, phase, op):
    """skill-level command for this frame (what System 2 would send to a skill policy)."""
    sk, P = PHASE_SKILL[phase], env.prompts
    if sk == "grasp":
        return P.subtask("grasp", task)
    if sk == "home":
        return P.subtask("home", task)
    if task.level == 1:
        return P.subtask("move_zone" if sk == "move" else "place_zone", task)
    if sk == "move":
        return P.subtask("move_station", task)
    if sk in ("rotate", "place"):
        return P.subtask("rotate", task, deg=int(round(op[1])))
    return P.subtask("flip", task, g=op[1])


def pose_subtask(env, task, phase, opk, val):
    """skill-level command for a Level 3 frame; opk = the env's op kind of this round (TR, PP = quarter turn at the
    station, PPS / PPM = pick-(turn-)place into slot P, SLIP = injected slip), val its face or turn (deg)."""
    sk, P = PHASE_SKILL[phase], env.prompts
    if sk == "stop":
        return P.subtask("absent" if task.target < 0 else "done", task)
    if sk == "grasp":
        return P.subtask("grasp", task)
    if sk == "home":
        return P.subtask("home", task)
    if opk == "TR":
        return P.subtask("move_station", task) if sk == "move" else P.subtask("flip", task, g=val)
    if opk == "PP":
        return P.subtask("rotate", task, deg=int(round(val)))
    if opk == "SLIP" or sk == "move":
        return P.subtask("move_slot", task)
    if opk == "PPM":
        return P.subtask("put_slot", task)
    return P.subtask("place_slot", task, deg=int(round(val)))


def steer_goals(env, expert, envs, n_ops, rng):
    """Level 2: pick goal faces that need n_ops scripted ops, so a batch is homogeneous without much resampling.
    one op: a side face. two ops: the bottom face (70 %) or the side face nearest the wrist-roll dead zone (30 %;
    it only needs two ops when it really is inside the zone, which the feasibility check then decides)."""
    _, Q = expert.dice_state()
    for e in envs:
        task = env.tasks[e]
        q = Q[e, task.target]
        top = top_face(q)[0]
        sides = expert.side_faces(q)
        if n_ops == 1:
            face = int(rng.choice(sides))
        elif rng.random() < 0.7:
            face = 7 - top
        else:
            face = min(sides, key=lambda f: abs((expert.psi(q, f) - 272.0 + 180.0) % 360.0 - 180.0))
        env.set_goal_face(e, face)


def contact_sheet(buf, path, n=8):
    idx = np.linspace(0, len(buf) - 1, n).astype(int)
    rows = [np.concatenate([buf.images[c][i][::2, ::2] for i in idx], 1) for c in buf.cams]
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def main():
    spec = SceneSpec()
    if args.die_shape == "cube":
        spec.dice.sphere_radius, spec.dice.size = None, 0.030
        spec.dice.colours = ("red", "yellow", "green", "blue", "blue")
    B = args.num_envs
    cams = [] if args.no_cameras else [c for c in args.cams.split(",") if c]
    if cams and B > 1 and not args.allow_multi_env_render:
        raise SystemExit("[collect] cameras + --num_envs > 1 gives blotchy frames in envs >= 1; use --num_envs 1 "
                         "(several processes in parallel) or pass --allow_multi_env_render")
    mats = args.materials if args.materials != "mixed" else ["wood" if e % 2 == 0 else "plastic" for e in range(B)]
    kinds = [k.split(":")[0] for k in args.mix.split(",")]
    w = np.array([float(k.split(":")[1]) for k in args.mix.split(",")])
    w = w / w.sum()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.log, f"collect_{stamp}" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    scene = DicePilotScene(spec, num_envs=B, n_dice=args.n_dice, cams=cams, device=args.device, materials=mats)
    env = DicePilotEnv(scene, seed=args.seed, lang=args.lang, randomize=not args.no_randomize)
    expert = Expert(scene)
    hz = spec.physics.control_hz
    dt = 1.0 / hz
    print(f"[collect] scene up in {time.time() - t0:.0f} s: {B} envs, {args.n_dice} dice, cams {cams}, materials {mats}")
    prior = json.loads(Path("/data_index.json").read_text())
    seen_layouts = {r["layout"] for r in prior}
    for metadata in Path("/aug").glob("*/dicepilot/episodes.jsonl"):
        for line in metadata.read_text().splitlines():
            record = json.loads(line)
            seen_layouts.add(hashlib.sha256(np.around(np.asarray(record["layout"], dtype="<f8"), 6).tobytes()).hexdigest())
    writer = None
    if not args.no_dataset:
        cam_hw = {c: (spec.cameras[c].height, spec.cameras[c].width) for c in cams}
        scene_meta = {"spec": spec.to_dict(), "cameras": {c: scene.camera_info(c) for c in cams},
                      "note": "camera poses are the nominal ones of env 0; per-episode mount offsets are in episodes.jsonl"}
        repo = args.repo_id or f"local/{os.path.basename(os.path.normpath(args.root))}"
        writer = DemoWriter(args.root, repo, hz, cam_hw, vocab(PHASES, SKILLS, PHASE_SKILL, spec.dice.numbering),
                            scene_meta)
        print(f"[collect] dataset {args.root} ({writer.num_episodes} episodes already there)")
    json.dump({"args": vars(args), "scene": spec.to_dict()}, open(os.path.join(out, "run.json"), "w"), indent=1, default=str)
    rng = np.random.default_rng(args.seed + 7919)
    kept, tried, n_sheet = 0, 0, {True: 0, False: 0}
    stats = {k: {"tried": 0, "kept": 0, "fail": {}} for k in kinds}
    attempts = open(os.path.join(out, "attempts.jsonl"), "a")

    def fail(kind, why):
        stats[kind]["fail"][why] = stats[kind]["fail"].get(why, 0) + 1

    n_present_w, error_w = weights(args.n_present), weights(args.errors)
    if any(int(k) > args.n_dice for k in n_present_w):
        raise SystemExit(f"[collect] --n_present asks for more dice than --n_dice {args.n_dice}")
    if writer is not None and B > 1 and POSE_KINDS & set(kinds):
        raise SystemExit("[collect] Level 3 kinds are recorded with --num_envs 1 (envs finish after different ops)")

    def draw(table):
        names = list(table)
        p = np.array([table[k] for k in names], float)
        return names[int(rng.choice(len(names), p=p / p.sum()))]

    def first_frame(e):
        """what the side camera sees of the target after the reset settle (pose.visible_faces with the episode's
        camera mount); S1 / S2 are re-labelled from it."""
        task = env.tasks[e]
        if task.target < 0:
            return {"scenario_sampled": task.scenario}
        cam = np.asarray(spec.cameras["side"].pos, float) + np.asarray(env.dr[e].get("side_cam_dpos_m", [0, 0, 0]))
        vis = pose.visible_faces(env.quat0[e][task.target], env.pos0[e][task.target], cam,
                                 numbering=spec.dice.numbering)
        rec = {"scenario_sampled": task.scenario, "visible_side": vis, "goal_top_visible": task.goal_face in vis}
        if task.scenario in ("S1", "S2"):
            task.scenario = "S1" if task.goal_face in vis else "S2"
        return rec

    def miss_point(e, Pe, k):
        """S6 missed placement: a release point 22-27 mm from slot P towards the robot and / or the mat centre, in
        the arm's reach, on the side-visible part of the mat, and clear of the other dice on the mat (Pe: this env's
        die positions, k: the target)."""
        c = np.asarray(env.tasks[e].slot_xy, float)
        others = [np.asarray(Pe[j][:2], float) for j in env.tasks[e].present if j != k]
        clear = spec.dice.size * math.sqrt(2) + spec.workspace.min_gap      # two dice at any yaw never touch
        mx, my = spec.mat.x_range, spec.mat.y_range
        h = spec.dice.size
        for _ in range(50):
            u = np.asarray([(-1.0, 0.0), (0.0, -1.0), (-0.7071, -0.7071)][int(rng.integers(3))])
            xy = c + rng.uniform(0.022, 0.027) * u
            if (in_reach(*xy) and mx[0] + h <= xy[0] <= mx[1] - h and my[0] + h <= xy[1] <= my[1] - h
                    and xy[1] >= spec.workspace.side_view_min_y
                    and all(np.linalg.norm(xy - o) >= clear for o in others)):
                return xy
        return None

    def inject(e, err, rnd, specs, dest, P, Q, target):
        """apply S6 error `err` to env e's op of this round if this is its round; True when injected.
        wrong_turn / miss_place: the final pick-turn-place into P; slip: the first op; wrong_flip: the first
        tilt-release (another side face that is feasible comes up instead)."""
        sp, slot = specs[e], env.tasks[e].slot_xy
        to_slot = sp is not None and sp[0] == "PP" and np.allclose(dest[e], slot)
        if err == "wrong_turn" and to_slot:
            specs[e] = ("PP", float(pose.wrap(sp[1] + float(rng.choice([90.0, -90.0])))))
            return True
        if err == "miss_place" and to_slot:
            m = miss_point(e, P[e], int(target[e]))
            if m is not None:
                dest[e] = m
            return m is not None
        if err == "slip" and rnd == 0:
            specs[e], dest[e] = ("PP", 0.0), np.asarray(slot, float)
            return True
        if err == "wrong_flip" and sp is not None and sp[0] == "TR":
            others = [f for f in expert.side_faces(Q[e, target[e]]) if f != sp[1]]
            rng.shuffle(others)
            obst = [o[[e]] for o in expert.obstacles(P, Q, target)]
            for f in others:
                if expert.tr_feasible(P[[e], target[e]], Q[[e], target[e]], [f], [e], obst)[0][0]:
                    specs[e] = ("TR", int(f))
                    return True
        return False

    def run(tr, envs, label, record=True):
        """execute a trajectory; label(e, phase_name) -> (phase, subtask, status, injected) for the recorded envs."""
        for k in range(int(round(tr.duration * hz))):
            name, q6 = tr.sample((k + 1) * dt)
            q6 = q6.numpy()
            if record and (not args.no_dataset or (cams and args.sheets)):
                obs = env.observe()
                a = rad_to_lerobot(q6)
                for e in envs:
                    ph, sub, st, inj = label(e, name)
                    bufs_[e].add(obs, e, a[e], ph, sub, status=st, injected=inj)
            env.step_rad(q6)
        expert.commit(tr)

    bufs_ = []

    def pose_batch(kind):
        """one Level 3 batch: reset (resampling envs without a feasible first op), then ops round by round from the
        true state (choose_pose) until every env is done, then home. S0 / S5 hold the home pose for --t_idle s.
        Returns (bufs, ops, plan_info, active, why0, extra, t_plan)."""
        nonlocal bufs_
        n_present = int(draw(n_present_w))
        t_plan, redo, why0 = 0.0, None, [""] * B
        errs, ff = [None] * B, [None] * B
        for attempt in range(args.resample + 1):
            env.reset(3, env_ids=redo, scenario=kind, n_present=n_present)
            if attempt == 0:
                for c in cams:
                    if scene.grab(c).astype(np.float32).std((1, 2, 3)).min() < 2.0:
                        raise RuntimeError(f"camera '{c}' returns blank frames; run scripts/scene/check_scene.py")
            for e in (range(B) if redo is None else redo):     # only the envs reset in this attempt
                ff[e] = first_frame(e)
            expert.reset_cmd(scene.q_target.cpu().numpy())
            if kind in ("S0", "S5"):
                ok, why0 = np.ones(B, bool), ["hold"] * B
                break
            tp = time.time()
            P, Q = expert.dice_state()
            target = np.array([env.tasks[e].target for e in range(B)])
            gt = np.array([env.tasks[e].goal_face for e in range(B)])
            gf = np.array([env.tasks[e].goal_front for e in range(B)])
            slot = np.array([env.tasks[e].slot_xy for e in range(B)])
            specs, left, dest = expert.choose_pose(P, Q, target, gt, gf, slot)
            ok = left > 0
            why0 = [f"ops_{int(v)}" for v in left]
            if kind == "S6":
                for e in range(B):
                    w_e = {k: v for k, v in error_w.items()
                           if k != "wrong_flip" or pose.n_flips(env.tasks[e].start_top, gt[e]) == 1}
                    if not w_e:
                        raise SystemExit("[collect] --errors leaves no error type for this S6 task")
                    errs[e] = env.tasks[e].error = draw(w_e)
            if ok.all() or attempt == args.resample:
                _, finfo = expert.plan_flip_round(P, Q, target, [s if o else None for s, o in zip(specs, ok)], dest)
                for e in np.where(ok)[0]:
                    if not finfo[e]["feasible"]:
                        ok[e], why0[e] = False, "plan_" + finfo[e]["why"]
            t_plan += time.time() - tp
            if ok.all() or attempt == args.resample:
                break
            redo = np.where(~ok)[0]
        active = ok.copy()
        for e in np.where(~ok)[0]:
            fail(kind, "no_feasible_task")
        ops, plan_info = [[] for _ in range(B)], [dict() for _ in range(B)]
        bufs_ = [EpisodeBuffer(cams) for _ in range(B)]
        extra = [{"n_present": n_present, **ff[e]} for e in range(B)]
        if kind in ("S0", "S5"):
            st = pose.STATUS.index("done" if kind == "S0" else "target_absent")
            run(expert.hold("idle", args.t_idle), np.where(active)[0],
                lambda e, name: ("idle", pose_subtask(env, env.tasks[e], "idle", None, None), st, 0))
            return bufs_, ops, plan_info, active, why0, extra, t_plan
        P, Q = expert.dice_state()
        injected = np.zeros(B, bool)
        for rnd in range(args.max_ops + 1):
            tp = time.time()
            specs, left, dest = expert.choose_pose(P, Q, target, gt, gf, slot, active)
            for e in np.where(active & (left < 0))[0]:
                active[e] = False
                fail(kind, f"round{rnd + 1}_no_op")
            going = np.array([active[e] and specs[e] is not None for e in range(B)])
            if not going.any():
                break
            if rnd == args.max_ops:
                for e in np.where(going)[0]:
                    active[e] = False
                    fail(kind, "max_ops")
                break
            inj = np.zeros(B, bool)
            if kind == "S6":
                for e in np.where(going & ~injected)[0]:
                    inj[e] = inject(e, errs[e], rnd, specs, dest, P, Q, target)
            slip = [e for e in range(B) if inj[e] and errs[e] == "slip"]
            tr, finfo = expert.plan_flip_round(P, Q, target, [specs[e] if going[e] else None for e in range(B)], dest)
            expert.make_slip(tr, slip)
            t_plan += time.time() - tp
            opk = [None] * B
            for e in np.where(going)[0]:
                if not finfo[e]["feasible"]:
                    active[e] = going[e] = False
                    fail(kind, ("inject_" if inj[e] else "") + f"plan_{finfo[e]['why']}")
                    continue
                sp = specs[e]
                val = sp[1] if sp[0] == "TR" else float(finfo[e].get("turn_deg", sp[1]))   # PP: turn as executed
                if e in slip:
                    opk[e] = "SLIP"
                elif sp[0] == "TR":
                    opk[e] = "TR"
                elif np.allclose(dest[e], np.asarray(env.tasks[e].slot_xy)) or (inj[e] and errs[e] == "miss_place"):
                    opk[e] = "PPM" if abs(val) < PPS_MOVE_DEG else "PPS"
                else:
                    opk[e] = "PP"
                ops[e].append([opk[e], val if sp[0] == "TR" else round(val, 1)]
                              + ([[round(float(v), 4) for v in dest[e]]] if sp[0] == "PP" else []))
                plan_info[e][f"round{rnd + 1}"] = {**{k: v for k, v in finfo[e].items() if k not in ("q_exp", "spec")},
                                                   "injected": bool(inj[e])}
            expert.freeze(tr, np.where(~going)[0])
            start = {e: len(bufs_[e]) for e in range(B)}
            run(tr, np.where(going)[0],
                lambda e, name: (lambda ph: (ph, pose_subtask(env, env.tasks[e], ph, opk[e], ops[e][-1][1]), 0,
                                             int(inj[e])))(expert.phase_label(name, opk[e])))
            P, Q = expert.dice_state()
            for e in np.where(going & inj)[0]:
                injected[e] = True
                extra[e]["error"] = {"type": errs[e], "round": rnd + 1, "start": start[e], "end": len(bufs_[e])}
        if kind == "S6":
            for e in np.where(active & ~injected)[0]:
                active[e] = False
                fail(kind, f"not_injected_{errs[e]}")
        tr = expert.hold("rest", 0.0)
        expert.add_home(tr, np.where(active)[0])
        run(tr, np.where(active)[0], lambda e, name: (name, pose_subtask(env, env.tasks[e], name, None, None),
                                                      int(name == "rest"), 0))
        return bufs_, ops, plan_info, active, why0, extra, t_plan

    for batch in range(args.max_batches):
        if kept >= args.episodes:
            break
        kind = kinds[int(rng.choice(len(kinds), p=w))]
        tb = time.time()
        extra = [dict() for _ in range(B)]
        if kind in POSE_KINDS:
            bufs, ops, plan_info, active, why0, extra, t_plan = pose_batch(kind)
        else:
            level, n_ops = KINDS[kind]
            # ---- tasks: resample until every env has a feasible plan of the wanted length
            env.reset(level)
            for c in cams:      # a camera that returns black frames (GPU out of memory, renderer bug) must not be recorded
                if scene.grab(c).astype(np.float32).std((1, 2, 3)).min() < 2.0:
                    raise RuntimeError(f"camera '{c}' returns blank frames; run scripts/scene/check_scene.py")
            if kind == "r":
                turns = rng.choice([float(v) for v in args.rot_turns.split(",")], B)
                steer_turn(env, range(B), turns)
            elif level == 2:
                steer_goals(env, expert, range(B), n_ops, rng)
            for attempt in range(args.resample + 1):
                expert.reset_cmd(scene.q_target.cpu().numpy())
                P, Q = expert.dice_state()
                target = np.array([env.tasks[e].target for e in range(B)])
                if level == 1:
                    place = np.array([env.tasks[e].place_xy for e in range(B)])
                    first = expert.plan_place(P, Q, target, place, seed=batch)
                    ok, why0 = first[1]["feasible"].copy(), [str(c) for c in first[1]["pre_class"]]
                else:
                    goal = np.array([env.tasks[e].goal_face for e in range(B)])
                    if kind == "r":
                        specs, left = [("PP", env.tasks[e].turn_deg) for e in range(B)], np.ones(B, int)
                    else:
                        specs, left = expert.choose_flip(P, Q, target, goal)
                    ok, why0 = (left == n_ops), [f"ops_{int(v)}" for v in left]
                    tr0 = None
                    if ok.all() or attempt == args.resample:    # full plan of the first op (finds PP grasps that do not solve)
                        tr0 = expert.plan_flip_round(P, Q, target, [s if o else None for s, o in zip(specs, ok)])
                        for e in np.where(ok)[0]:
                            if not tr0[1][e]["feasible"]:
                                ok[e], why0[e] = False, "plan_" + tr0[1][e]["why"]
                    first = (specs, left, tr0)
                if ok.all() or attempt == args.resample:
                    break               # `first` was planned from the state the envs are in now
                env.reset(level, env_ids=np.where(~ok)[0])
                if kind == "r":
                    steer_turn(env, np.where(~ok)[0], turns)
                elif level == 2:
                    steer_goals(env, expert, np.where(~ok)[0], n_ops, rng)
            active = ok.copy()
            for e in np.where(~ok)[0]:
                fail(kind, "no_feasible_task")
            ops = [[] for _ in range(B)]
            plan_info = [dict() for _ in range(B)]
            bufs = [EpisodeBuffer(cams) for _ in range(B)]
            t_plan = time.time() - tb
            # ---- execute (one round for Level 1, n_ops rounds for Level 2), recording the active envs
            for rnd in range(n_ops):
                tp = time.time()
                if level == 1:
                    tr, info = first
                    feas = info["feasible"]
                    kind_e = [None] * B
                    for e in range(B):
                        ops[e].append(("PICK_PLACE", [round(float(v), 4) for v in place[e]]))
                        plan_info[e] = {"heading_deg": float(info["heading_deg"][e]), "lift_h": float(info["lift_h"][e]),
                                        "path_err_mm": float(info["path_err_mm"][e]), "pre_class": info["pre_class"][e]}
                else:
                    specs, left = first[:2] if rnd == 0 else expert.choose_flip(P, Q, target, goal, active=active)
                    specs = list(specs)
                    for e in range(B):          # the remaining op count must match the plan made at reset
                        if active[e] and left[e] != n_ops - rnd:
                            active[e] = False
                            fail(kind, f"round{rnd + 1}_ops_{int(left[e])}")
                        if not active[e]:
                            specs[e] = None
                    tr, finfo = first[2] if rnd == 0 else expert.plan_flip_round(P, Q, target, specs)
                    feas = np.array([i["feasible"] for i in finfo])
                    kind_e = [i["kind"] for i in finfo]
                    for e in range(B):
                        if active[e]:
                            ops[e].append(specs[e])
                            plan_info[e][f"round{rnd + 1}"] = {k: v for k, v in finfo[e].items() if k not in ("q_exp", "spec")}
                for e in range(B):
                    if active[e] and not feas[e]:
                        active[e] = False
                        fail(kind, f"plan_{plan_info[e].get('pre_class') or plan_info[e].get(f'round{rnd + 1}', {}).get('why')}")
                expert.freeze(tr, np.where(~active)[0])
                if rnd == n_ops - 1:
                    expert.add_home(tr, np.where(active)[0])
                t_plan += time.time() - tp
                n_ticks = int(round(tr.duration * hz))
                for k in range(n_ticks):
                    name, q6 = tr.sample((k + 1) * dt)
                    q6 = q6.numpy()
                    if not args.no_dataset or (cams and args.sheets):
                        obs = env.observe()
                        a = rad_to_lerobot(q6)
                        for e in np.where(active)[0]:
                            ph = expert.phase_label(name, kind_e[e])
                            bufs[e].add(obs, e, a[e], ph, subtask_text(env, env.tasks[e], ph, ops[e][-1]),
                                    status=int(ph == "rest"))
                    env.step_rad(q6)
                expert.commit(tr)
                P, Q = expert.dice_state()
        # ---- accept / drop
        t_exec = time.time() - tb - t_plan
        tw = time.time()
        n_ok = 0
        for e in range(B):
            task = env.tasks[e]
            stats[kind]["tried"] += 1
            tried += 1
            rep = env.check(e) if active[e] else {"success": False, "skipped": True}
            if task.level == 3:
                extra[e]["reasoning"] = pose.reasoning(
                    pose.slots_of(env.quat0[e][task.target]) if task.target >= 0 else None,
                    extra[e].get("visible_side", []), (task.goal_face, task.goal_front), spec.dice.numbering,
                    task.scenario, CANON_TARGET[task.refer_by].format(c=task.colour, n=task.start_top))
            rec = {"batch": batch, "env": e, "kind": kind, "task": task.to_dict(), "instruction": env.instructions[e],
                   "layout": env.layouts[e], "ops": ops[e], "plan": plan_info[e], "randomisation": env.dr[e],
                   "report": rep, "first_plan": why0[e], **extra[e]}
            digest = hashlib.sha256(np.around(np.asarray(env.layouts[e], dtype="<f8"), 6).tobytes()).hexdigest()
            eligible = int(digest[:12], 16) % 100 < 80 and digest not in seen_layouts
            rec["layout_hash"] = digest
            rec["train_eligible"] = eligible
            good = bool(rep["success"]) and eligible
            if bool(rep["success"]) and not eligible:
                fail(kind, "duplicate" if digest in seen_layouts else "split_excluded")
            if active[e] and not bool(rep["success"]):
                bad = [k for k in ("flat", "at_rest", "released", "others_ok", "in_zone", "face_ok", "on_mat", "turn_ok",
                                   "front_ok", "in_slot", "yaw_ok") if rep.get(k) is False]
                fail(kind, "exec_" + "+".join(bad))
            if good and kept < args.episodes:
                if writer is not None:
                    rec["episode_index"] = writer.add_episode(
                        bufs[e], task, env.instructions[e],
                        {k: rec[k] for k in ("kind", "layout", "layout_hash", "train_eligible", "ops", "plan", "randomisation", "report", *extra[e])})
                seen_layouts.add(digest)
                kept += 1
                n_ok += 1
                stats[kind]["kept"] += 1
            if cams and len(bufs[e]) and n_sheet[good] < args.sheets:
                contact_sheet(bufs[e], os.path.join(out, f"{'ok' if good else 'fail'}_{kind}_b{batch}_e{e}.png"))
                n_sheet[good] += 1
            attempts.write(json.dumps(rec, default=str) + "\n")
        attempts.flush()
        if writer is not None and writer.num_episodes > 0:
            writer.checkpoint()
        json.dump({"kept": kept, "tried": tried, "by_kind": stats, "wall_s": round(time.time() - t0)},
                  open(os.path.join(out, "summary.json"), "w"), indent=1)
        print(f"[collect] batch {batch} kind {kind}: {n_ok}/{B} kept (total {kept}/{args.episodes}, tried {tried}); "
              f"plan {t_plan:.0f} s, run {t_exec:.0f} s, write {time.time() - tw:.0f} s | "
              f"{json.dumps({k: [v['kept'], v['tried']] for k, v in stats.items()})}")
    if writer is not None:
        writer.close()
    print("[collect] summary", json.dumps(stats))
    print(f"[collect] done: kept {kept} of {tried} attempts in {time.time() - t0:.0f} s; log {out}")


try:
    main()
except BaseException:   # noqa: BLE001
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(1)
os._exit(0)  # app.close() hangs in this container
