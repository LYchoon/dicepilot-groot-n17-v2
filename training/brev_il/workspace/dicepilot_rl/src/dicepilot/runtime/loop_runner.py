"""The whole loop, independent of where it runs (docs/Real_Arm_Port_Plan_v0.1.md R0 item 1; logic from the sim-only
scripts/archive/run_loop_sim_v1.py, docs/Whole_Loop_Plan_v0.1.md + docs/Learned_Decisions_Plan_v0.1.md):

  instruction -> System 2 (VLM goal JSON) -> look (SAM 3.1 + fit + VLM reads) -> op choice (H1 heads + chooser, or
  the IK planner) -> stage 1 (mover v4 / scripted approach) -> unified wrist policy until home -> look -> check -> ...

Backend interface (dicepilot.runtime.sim_backend.SimBackend, dicepilot.real.env.RealBackend):
  name                   "sim" | "real"
  q_cmd()                (6,) rad: the last commanded joint targets
  joints()               (6,) LeRobot units: the measured joints now
  observe(images=True)   {"state": (6,) float32 LeRobot units, "images": {"side": (H, W, 3) uint8, "wrist": ...}}
  step_rad(q6) / step(a) one control period towards joint targets in rad / in LeRobot units
  settle(q6)             wait until the arm sits at q6 (rad); the simulator returns at once
  side_camera()          (K, T): intrinsics and env <- OpenGL camera pose of the side image observe() returns
  reset_task(tk)         start state of a task (sim: reset; real: the user lays out the dice, the arm goes home)
  truth()                the dice on the mat [{"colour", "top", "x", "y", "yaw", "z", "quat", "k"}] or None (unknown)
  check(tk, row)         {"success": bool, ...}: the physical outcome (sim: env.check; real: the user's verdict)
  ask(question, tk)      the user's answer when the loop asks back (sim: the plain canonical sentence)

Planner state: built from the perceived dice table only, indexed like the table (the sim-only version used the
simulator's arrays). Orientation (--orient):
  truth  sim only: the true orientation turned by the perceived yaw error (as the sim loop of 11/22-11/23)
  read   top read + side-face read + numbering (dicepilot.planning.loop.quat_from_top_side); no simulator state.
         Side read: digit probabilities of the rectified side face in 4 turns (VLM endpoint choice with images),
         --side_method upright | rot4 (dicepilot.planning.loop.choose_side)
The oracle variant (sim only) uses the true table and the true orientations.
"""
from __future__ import annotations

import json
import math
import os
import time
import types

import numpy as np
from PIL import Image

from ..data.units import lerobot_to_rad, rad_to_lerobot
from ..expert.heads import Heads
from ..expert.skills import Expert
from ..planning import choice as CH
from ..planning import loop as L
from ..policy.condition import load_pools, unified_extra
from ..scene.faces import quat_axis_angle, quat_for_top, quat_mul, yaw_of_die
from ..skill_commands import command
from ..tasks import Task

TIMEOUT = {"pp": 520, "flip": 570, "rot": 570}         # control steps per op, as the skill evaluation scenes
SKILL_OF = {"PICK_PLACE": "pp", "TR": "flip", "PP": "rot"}


def half(img):
    h, w, _ = img.shape
    return img.reshape(h // 2, 2, w // 2, 2, 3).astype(np.float32).mean((1, 3)).round().astype(np.uint8)


def wrap90(a):
    return (a + 45.0) % 90.0 - 45.0


def task_from(d):
    d = dict(d)
    for k in ("place_xy", "slot_xy"):
        if d.get(k) is not None:
            d[k] = tuple(d[k])
    return Task(**d)


def jdefault(o):
    return o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))


class LoopRunner:
    def __init__(self, be, spec, args, pol, vlm, perc, out):
        self.be, self.spec, self.a, self.out = be, spec, args, out
        self.pol, self.vlm, self.perc = pol, vlm, perc
        os.makedirs(os.path.join(out, "looks"), exist_ok=True)
        self.expert = Expert(types.SimpleNamespace(n=1, spec=spec))       # kinematics + IK planner, no Isaac
        self.dt = 1.0 / spec.physics.control_hz
        self.home = rad_to_lerobot(np.asarray(spec.robot.home_q, float))
        info = pol.call_endpoint("info", requires_input=False)
        assert int(info["input_features"]["observation.state"][0]) == 13 and info.get("condition"), "unified policy needed"
        self.info = info
        self.pol_cams = [k.split(".")[-1] for k in info["input_features"] if k.startswith("observation.images.")]
        self.heads = Heads(args.heads) if args.heads else None
        self.pools = load_pools(args.pools)
        self.zone = (spec.zone.centre[0], spec.zone.centre[1], spec.zone.inner / 2 - spec.dice.size / 2)
        self.station = tuple(spec.workspace.flip_station)
        self.mat = spec.mat
        self.rest_z = float(spec.die_rest_z)
        self.FIX = set(f for f in args.fixes.split(",") if f)
        if self.heads is not None:
            self.FIX.discard("yaw")                                 # the yaw search is an IK search
        assert args.orient == "read" or be.name == "sim", "--orient truth needs the simulator"
        assert args.variant == "full" or be.name == "sim", "the oracle variant needs the simulator"
        self.side_read = args.side_read if args.side_read is not None else (args.orient == "read")
        self.last = {}                                              # crops / faces of the last look, per table entry

    # ------------------------------------------------------------------------------------------ motion helpers
    def move_to(self, q_goal, n, tr):
        """min-jerk joint move from the commanded pose to q_goal (rad, (6,)) in n control steps."""
        q0 = np.asarray(self.be.q_cmd(), np.float64).reshape(1, 6)
        q1 = np.asarray(q_goal, np.float64).reshape(1, 6)
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.be.observe(images=False)
            self.be.step_rad(q0 + (q1 - q0) * s)
            tr["steps"] += 1

    # ------------------------------------------------------------------------------------------ look
    def look(self, tid, n_look, tr):
        """turn to the look pose, take the side image, perceive + read, turn back. Returns (table, truth, match, rec)."""
        a = self.a
        q_back = np.asarray(self.be.q_cmd(), np.float64).reshape(6)
        q_look = q_back.copy()
        q_look[0] = a.look_pan
        self.move_to(q_look, a.move_steps, tr)
        self.move_to(q_look, 10, tr)                                # hold: the arm settles
        self.be.settle(q_look)
        obs = self.be.observe()
        img = np.ascontiguousarray(obs["images"]["side"])
        K, T = self.be.side_camera()
        ts = time.perf_counter()
        r = self.perc.call_endpoint("perceive", {"image": img, "K": np.asarray(K), "T": np.asarray(T),
                                                 "die_size": self.spec.dice.size,
                                                 "surface_z": self.spec.die_rest_z - self.spec.dice.size / 2})
        t_perc = (time.perf_counter() - ts) * 1e3
        mat = self.mat
        keep = [j for j, d in enumerate(r["dets"]) if mat.x_range[0] < d["x"] < mat.x_range[1]
                and mat.y_range[0] < d["y"] < mat.y_range[1]]
        table, t_read = [], 0.0
        if keep:
            rr = self.vlm.call_endpoint("chat", {"images": [[r["crops"][j], r["tops"][j]] for j in keep],
                                                 "prompts": [L.READ_DIE] * len(keep), "max_tokens": 40})
            t_read = rr["ms"]
            lps = None
            if self.side_read:                  # side face: digit probabilities of the image in its 4 turns
                rs = self.vlm.call_endpoint("choice", {
                    "prompts": [L.SIDE_PROMPT] * (4 * len(keep)), "labels": L.SIDE_LABELS,
                    "images": [[np.ascontiguousarray(np.rot90(r["sides"][j], k))] for j in keep for k in range(4)]})
                lps = L.side_logprobs(rs["logits"]).reshape(len(keep), 4, 6)
                t_read += rs["ms"]
            for n, (j, txt) in enumerate(zip(keep, rr["texts"])):
                c, top = L.parse_read(txt)
                d = r["dets"][j]
                row = {"colour": c, "top": top, "x": float(d["x"]), "y": float(d["y"]), "yaw": float(d["yaw"]),
                       "iou": d["iou"], "score": d["score"], "read": txt.strip()[:80]}
                if lps is not None:
                    row.update(side_dir=float(d["side_dir"]), side_lp=np.round(lps[n], 3).tolist())
                    row["side"] = self.side_of(row)
                table.append(row)
        self.last["crops"] = [r["crops"][j] for j in keep]
        self.last["tops"] = [r["tops"][j] for j in keep]
        self.last["sides"] = [r["sides"][j] for j in keep] if "sides" in r else []
        truth = self.be.truth()
        m = L.match_truth(table, [(d["x"], d["y"]) for d in truth]) if truth else {}
        rec = {"n_det": len(table), "n_true": None if truth is None else len(truth), "matched": len(m),
               "ms": {"perceive": round(t_perc, 1), "read": round(t_read, 1), **r["ms"]}}
        if truth:
            rec.update(
                xy_err_mm=[round(math.hypot(table[i]["x"] - truth[k]["x"], table[i]["y"] - truth[k]["y"]) * 1e3, 1)
                           for i, k in m.items()],
                yaw_err_deg=[round(float(wrap90(table[i]["yaw"] - truth[k]["yaw"])), 1) for i, k in m.items()],
                colour_ok=[table[i]["colour"] == truth[k]["colour"] for i, k in m.items()],
                top_ok=[table[i]["top"] == truth[k]["top"] for i, k in m.items()])
            if self.side_read and all(t.get("quat") is not None for t in truth):
                rec["side_ok"] = [table[i]["side"] == L.face_toward(truth[k]["quat"], table[i]["side_dir"])
                                  for i, k in m.items()]
                rec["side_true"] = [L.face_toward(truth[k]["quat"], table[i]["side_dir"]) for i, k in m.items()]
        if n_look is not None:
            Image.fromarray(img).save(os.path.join(self.out, "looks", f"{tid}_look{n_look}.png"))
            if self.side_read and self.last["sides"]:
                tiles = [np.concatenate([self.last["tops"][i], self.last["sides"][i]], 0) for i in range(len(keep))]
                Image.fromarray(np.concatenate(tiles, 1)).save(os.path.join(self.out, "looks", f"{tid}_look{n_look}_faces.png"))
        self.move_to(q_back, self.a.move_steps, tr)
        return table, truth, m, rec

    def reread(self, table):
        """every top face read again in 4 rotations; majority of the readable answers (tie: the first read stays)."""
        n = len(table)
        if not n:
            return {}
        imgs = [[self.last["crops"][i], np.ascontiguousarray(np.rot90(self.last["tops"][i], k))] for i in range(n)
                for k in range(4)]
        rr = self.vlm.call_endpoint("chat", {"images": imgs, "prompts": [L.READ_DIE] * len(imgs), "max_tokens": 40})
        changed = {}
        for i in range(n):
            votes = [L.parse_read(t)[1] for t in rr["texts"][4 * i:4 * i + 4]]
            c = {v: votes.count(v) for v in votes if v is not None}
            if c:
                best = max(c.values())
                top = table[i]["top"] if c.get(table[i]["top"], 0) == best else max(c, key=c.get)
                if top != table[i]["top"]:
                    changed[i] = [table[i]["top"], top]
                    table[i]["top"] = top
            table[i]["votes"] = votes
        return {"ms": round(rr["ms"], 1), "changed": changed}

    def side_of(self, d):
        """the side number of a table entry from its stored probabilities and its CURRENT top (a re-read top changes
        which numbers are possible)"""
        if d.get("side_lp") is None:
            return d.get("side")
        return L.choose_side(d["side_lp"], d.get("top"), d["side_dir"], self.a.side_method)

    # ------------------------------------------------------------------------------------------ planner state
    def planner_state(self, tab, truth, m):
        """P (1, M, 3), Q (1, M, 4) for the M perceived dice (table order) and per-die orientation sources."""
        M = len(tab)
        P, Q, src = np.zeros((1, M, 3)), np.zeros((1, M, 4)), []
        zc = np.array([0.0, 0.0, 1.0])
        for i, d in enumerate(tab):
            P[0, i] = [d["x"], d["y"], d.get("z", self.rest_z)]
            q, s = None, None
            if d.get("quat") is not None:                         # oracle table: the true orientation
                q, s = np.asarray(d["quat"], float), "true"
            elif self.a.orient == "truth" and truth and m.get(i) is not None and truth[m[i]].get("quat") is not None:
                qt = np.asarray(truth[m[i]]["quat"], float)
                dyaw = float(wrap90(d["yaw"] - yaw_of_die(qt)))
                q, s = quat_mul(quat_axis_angle(zc, math.radians(dyaw)), qt), "truth_turned"
            elif d.get("side_dir") is not None:
                d["side"] = self.side_of(d)
                q = L.quat_from_top_side(d.get("top"), d["side"], d["side_dir"])
                s = "read" if q is not None else None
            if q is None:                                           # the side faces' numbers are unknown
                q, s = quat_for_top(int(d.get("top") or 1), d["yaw"]), "top_only"
            Q[0, i] = q
            src.append(s)
        return P, Q, src

    # ------------------------------------------------------------------------------------------ one op
    def run_op(self, tid, n_op, spec_op, k, Pe, Qe, tab, tr, frames):
        """plan + stage 1 + policy for one op on table die k from the planner state (Pe, Qe). Returns the record."""
        be, expert, heads, dt = self.be, self.expert, self.heads, self.dt
        skill = SKILL_OF[spec_op[0]]
        rec = {"op": n_op, "spec": [spec_op[0], spec_op[1] if len(spec_op) > 1 else None], "skill": skill}
        tgt1 = np.array([k])
        expert.reset_cmd(np.asarray(be.q_cmd(), np.float64).reshape(1, 6))
        rel_roll, pkind, pinfo, finfo = None, None, None, None
        if skill == "pp":
            for seed in range(6):
                trj, pinfo = expert.plan_place(Pe, Qe, tgt1, np.array([spec_op[1]]), seed=seed)
                feasible = bool(pinfo["feasible"][0])
                if feasible:
                    break
        else:
            trj, finfo = expert.plan_flip_round(Pe, Qe, tgt1, [spec_op])
            feasible, pkind = bool(finfo[0]["feasible"]), finfo[0]["kind"]
            if skill == "rot":
                n = 0
                while feasible and (n + 1) * dt <= trj.duration + 1e-9:
                    pname, q6r = trj.sample((n + 1) * dt)
                    if expert.phase_label(pname, pkind) == "put_down":
                        rel_roll = float(rad_to_lerobot(q6r.numpy())[0][4])
                        break
                    n += 1
        hrec, exp_ok = None, feasible
        if heads is not None:           # no IK: the op was chosen from the H1 scores; grasp, roll, hand-over by the heads
            kind = {"pp": "pick", "flip": "tr", "rot": "rot"}[skill]
            op = ("PICK_PLACE", tuple(float(v) for v in spec_op[1])) if skill == "pp" else tuple(spec_op)
            x, y = float(Pe[0, k, 0]), float(Pe[0, k, 1])
            phi, probs = heads.grasp(Pe[0], Qe[0], k, op)
            hrec = {"kind": kind, "p_ok": round(heads.p_op(Pe[0], Qe[0], k, op), 4), "phi": round(phi, 2),
                    "probs": None if probs is None else np.round(probs, 4).tolist(),
                    "target": heads.handover(kind, x, y, phi), "expert_feasible": bool(feasible),
                    "expert_release_roll": rel_roll}
            if skill == "rot":
                hrec["release_roll"] = rel_roll = round(heads.release_roll(x, y, phi, op[1]), 3)
            rec["heads"] = hrec
            feasible = True
        rec["feasible"] = feasible
        if not feasible:
            rec["why"] = pinfo["pre_class"][0] if skill == "pp" else finfo[0].get("why")
            return rec
        n_tot = 0
        if exp_ok:
            while expert.phase_label(trj.sample((n_tot + 1) * dt)[0], pkind) == "approach":
                n_tot += 1
        if hrec is not None and exp_ok:     # the expert's hand-over for the same op: for the log only
            from ..policy.reach import handover_diag
            hrec.update(handover_diag(expert.kin, hrec["target"].astype(np.float32),
                                      trj.sample(n_tot * dt)[1].numpy().reshape(6)))
        yaw_s = wrap90(yaw_of_die(Qe[0, k]))
        xy = np.asarray(Pe[0, k, :2], np.float32)
        turn = spec_op[1] / 90.0 if skill == "rot" else None
        extra = unified_extra(skill, xy, yaw_s / 45.0, self.pools, f"{tid}/op{n_op}",
                              place_xy=spec_op[1] if skill == "pp" else None, turn=turn, release_roll=rel_roll)
        cols = [d["colour"] for d in tab]
        pos = np.array([[d["x"], d["y"]] for d in tab])
        try:
            cmd = command(skill, cols, pos, k, quat=Qe[0, k], face=spec_op[1] if skill == "flip" else None,
                          turn_deg=spec_op[1] if skill == "rot" else None)
        except ValueError as e:     # a die that is not flat (leans on another): name the face by its horizontal heading
            from ..scene.faces import FACE_NORMALS, quat_rotate
            from ..skill_commands import DIRS8, TEMPLATES, target_phrase
            nrm = quat_rotate(Qe[0, k], FACE_NORMALS[int(spec_op[1])])
            hd = DIRS8[int(round(math.degrees(math.atan2(nrm[1], nrm[0])) / 45.0)) % 8]
            cmd = {"text": TEMPLATES["flip"].format(t=target_phrase(cols, pos, k)[0], d=hd)}
            rec["command_fallback"] = str(e)
        if hrec is not None:                                    # no-IK stage 1: mover v4, min-jerk, 45 steps
            a0 = rad_to_lerobot(np.asarray(be.q_cmd(), np.float64).reshape(1, 6))[0].astype(np.float64)
            a1 = np.asarray(hrec["target"], np.float64)
            hrec["target"] = np.round(a1, 3).tolist()
            for i in range(heads.steps):
                be.observe(images=False)
                be.step_rad(lerobot_to_rad(heads.command(a0, a1, i))[None])
                tr["steps"] += 1
            n_tot = heads.steps
        else:
            for i in range(n_tot):
                be.observe(images=False)                        # keeps the renderer in step, as in eval_skill.py
                be.step_rad(trj.sample((i + 1) * dt)[1].numpy())
                tr["steps"] += 1
        self.pol.call_endpoint("reset", {"task": cmd["text"]})
        returned, at_home, left_home, steps = False, 0, False, n_tot
        for t in range(n_tot, TIMEOUT[skill]):
            obs = be.observe()
            if t == n_tot:
                rc = self.pol.call_endpoint("condition", {"task": cmd["text"],
                                                          "side": np.ascontiguousarray(obs["images"]["side"])})
                rec["condition_ms"] = round(float(rc["ms"]), 1)
            if t % 10 == 0:
                frames.append(np.concatenate([half(obs["images"]["side"]), half(obs["images"]["wrist"])], 0))
            o = {"observation.state": np.concatenate([np.asarray(obs["state"], np.float32), extra]), "task": cmd["text"]}
            for c in self.pol_cams:
                o[f"observation.images.{c}"] = np.ascontiguousarray(obs["images"][c])
            r = self.pol.call_endpoint("get_action", {"observation": o})
            be.step(np.asarray(r["action"], np.float32))
            steps = t + 1
            tr["steps"] += 1
            d = float(np.abs(np.asarray(be.joints(), np.float64) - self.home)[:5].max())
            left_home = left_home or d > 10.0
            at_home = at_home + 1 if (left_home and d < 4.0) else 0
            if at_home >= 15:
                returned = True
                break
        rec.update(command=cmd["text"], steps=steps, scripted_steps=n_tot, returned_home=returned,
                   state_extra=np.round(extra.astype(np.float64), 4).tolist())
        return rec

    def heads_choose(self, goal, Pe, Qo, k, key):
        """--heads: (spec_op | None (no candidate) | "done", record). Zone / turn goals: the one op if H1 >= 0.5. Top-face
        goals: face-table candidates scored by H1, picked by --chooser (A's pick logged)."""
        heads, zone = self.heads, self.zone
        P0, Q0 = Pe[0], Qo[0]
        if goal["kind"] in ("zone", "turn"):
            op = ("PICK_PLACE", (float(zone[0]), float(zone[1]))) if goal["kind"] == "zone" else ("PP", float(goal["turn_deg"]))
            p = heads.p_op(P0, Q0, k, op)
            return (op if p >= 0.5 else None), {"p_ok": round(p, 4)}
        g = {"top": int(goal["face"]), "front": None}
        now = CH.state(Q0[k])
        if CH.meets(now, g):
            return "done", None
        Ln, cands = CH.enumerate_candidates(heads, P0, Q0, k, g)
        if Ln is None:
            return None, {"why": "no sequence reaches the goal"}
        cands = CH.score_candidates(heads, P0, Q0, k, cands, key)
        ia, rec = CH.choose(cands, "A"), {"L": Ln, "n_cands": len(cands), "chooser": self.a.chooser}
        i = ia
        if self.a.chooser in ("B", "C"):
            pb, pc = CH.prompts(now, g, cands)
            r = self.vlm.call_endpoint("choice", {"prompts": [pb if self.a.chooser == "B" else pc], "labels": list(CH.LETTERS)})
            probs = CH.probs_from_logits(np.asarray(r["logits"])[0], len(cands))
            i = CH.choose(cands, self.a.chooser, probs)
            rec.update(probs=np.round(probs, 4).tolist(), ms=round(float(r["ms"]), 1))
        rec.update(chosen=None if i is None else cands[i]["label"], A=None if ia is None else cands[ia]["label"],
                   cands=[{k2: c[k2] for k2 in ("label", "ops", "reaches", "score")} for c in cands])
        if i is None:
            return None, rec
        op = cands[i]["ops"][0]
        return ((op[0], int(op[1])) if op[0] == "TR" else (op[0], float(op[1]))), rec

    # ------------------------------------------------------------------------------------------ one task
    def run_task(self, ti, tk, res_f):
        a, be, expert = self.a, self.be, self.expert
        ts = time.time()
        tid = tk["task_id"]
        be.reset_task(tk)
        tr, frames, ops, looks = {"steps": 0}, [], [], []
        save = ti < a.save_looks
        tab, truth, m, lrec = self.look(tid, 0 if (save or a.looks_only) else None, tr)
        looks.append(lrec)
        if a.looks_only:
            res_f.write(json.dumps({"task_id": tid, "kind": tk["kind"], "look": lrec, "table": tab,
                                    "truth": [{k: v for k, v in t.items() if k != "quat"} for t in (truth or [])],
                                    "match": {str(i): j for i, j in m.items()}}, default=jdefault) + "\n")
            res_f.flush()
            side = f", side {sum(lrec['side_ok'])}" if "side_ok" in lrec else ""
            print(f"[loop] look {ti + 1} {tid}: det {lrec['n_det']} / {lrec['n_true']}, matched {lrec['matched']}, "
                  f"colour {sum(lrec.get('colour_ok', []))}, top {sum(lrec.get('top_ok', []))}{side}")
            return None
        k_true = tk["task"]["target"]                               # the target's index in truth() ("k")
        true_goal = L.goal_of_task(tk["task"], k_true)
        row = {"task_id": tid, "kind": tk["kind"], "variant": a.variant, "backend": be.name, "orient": a.orient,
               "instruction": tk["instruction"], "true_goal": true_goal}

        def truth_k(table, tru, mm, i):
            """the true die ("k") behind table entry i, None when unknown"""
            if a.variant == "oracle":
                return table[i]["k"]
            return None if (not tru or mm.get(i) is None) else tru[mm[i]]["k"]

        # ---- System 2
        if a.variant == "full":
            rr = self.vlm.call_endpoint("chat", {"images": [[]], "prompts": [L.DSL_LOOP.replace("{s}", tk["instruction"])],
                                                 "max_tokens": 120})
            ans = rr["texts"][0]
            goal, gerr = L.goal_from_answer(tab, ans)
            row.update(system2={"answer": ans.strip()[:300], "ms": round(rr["ms"], 1), "error": gerr})
            clar = {"reread": None, "asked": None, "answer2": None, "colour_fallback": False}
            if goal is None and "reread" in self.FIX and (gerr or "").startswith("die:"):
                clar["reread"] = self.reread(tab)
                goal, gerr = L.goal_from_answer(tab, ans)
            if goal is None and "ask" in self.FIX:
                clar["asked"] = be.ask(f"I could not work out the task ({gerr}). Please say it again plainly:", tk)
                rr2 = self.vlm.call_endpoint("chat", {"images": [[]], "prompts": [L.DSL_LOOP.replace("{s}", clar["asked"])],
                                                      "max_tokens": 120})
                ans = rr2["texts"][0]
                clar["answer2"] = ans.strip()[:300]
                goal, gerr = L.goal_from_answer(tab, ans)
            if goal is None and "colour" in self.FIX and (gerr or "").startswith("die:"):
                goal, gerr = L.goal_from_answer(tab, ans, colour_fallback=True)
                clar["colour_fallback"] = goal is not None
            row["clarify"] = clar
            row["system2"]["error_final"] = gerr
        else:
            tab, m = truth, {i: i for i in range(len(truth))}
            goal = L.goal_of_task(tk["task"], [i for i, d in enumerate(truth) if d["k"] == k_true][0])
            row.update(system2=None)
        k_sim = None if goal is None else truth_k(tab, truth, m, goal["die"])
        row["goal"] = goal
        row["goal_ok"] = bool(goal is not None and goal["kind"] == true_goal["kind"]
                              and goal.get("face") == true_goal.get("face") and goal.get("turn_deg") == true_goal.get("turn_deg"))
        row["target_ok"] = bool(k_sim == k_true) if truth else None
        verdict, stop = False, None
        i_tab = None if goal is None else goal["die"]
        if goal is None:
            stop = "no_goal"
        cur_tab, cur_truth, cur_m = tab, truth, m
        while stop is None:
            if len(ops) >= a.max_ops:
                stop = "op_cap"
                break
            Pe, Qe, osrc = self.planner_state(cur_tab, cur_truth, cur_m)
            offsets = [0.0] + ([d for v in (5, 10, 15, 20) for d in (v, -v)]
                               if ("yaw" in self.FIX and a.variant == "full") else [])
            tries, orec, off = [], None, 0.0
            for off in offsets:                 # the perceived yaw is uncertain: search it when nothing is feasible
                Qo = Qe.copy()
                if off:
                    Qo[0, i_tab] = quat_mul(quat_axis_angle([0, 0, 1], math.radians(off)), Qe[0, i_tab])
                if self.heads is not None:
                    spec_op, crec = self.heads_choose(goal, Pe, Qo, i_tab, f"{tid}/op{len(ops)}")
                    if spec_op == "done":
                        stop = "planner_says_done"
                        break
                    if spec_op is None:
                        tries.append([off, "heads: no candidate", crec])
                        continue
                elif goal["kind"] == "zone":
                    spec_op = ("PICK_PLACE", (float(self.zone[0]), float(self.zone[1])))
                elif goal["kind"] == "turn":
                    spec_op = ("PP", float(goal["turn_deg"]))
                else:
                    expert.reset_cmd(np.asarray(be.q_cmd(), np.float64).reshape(1, 6))
                    specs, left = expert.choose_flip(Pe, Qo, np.array([i_tab]), np.array([goal["face"]]))
                    s = specs[0]
                    if s is None:           # choose_flip: None = goal already on top (left 0) or no feasible op (-1)
                        if int(left[0]) >= 0:
                            stop = "planner_says_done"
                            break
                        tries.append([off, "choose_flip: no feasible op"])
                        continue
                    spec_op = tuple(s)
                orec = self.run_op(tid, len(ops), spec_op, i_tab, Pe, Qo, cur_tab, tr, frames)
                orec["orient_src"] = osrc[i_tab]
                if self.heads is not None:
                    orec["choice"] = crec
                if orec["feasible"]:
                    break
                tries.append([off, orec.get("why")])
            if stop is not None:
                break
            if orec is None or not orec["feasible"]:
                ops.append({"op": len(ops), "feasible": False, "plan_tries": tries, "orient_src": osrc[i_tab]})
                stop = "no_plan"
                break
            orec["yaw_offset"], orec["plan_tries"] = off, tries
            tab2, truth2, m2, lrec = self.look(tid, len(ops) + 1 if save else None, tr)
            looks.append(lrec)
            if a.variant == "oracle":
                tab2, m2 = truth2, {i: i for i in range(len(truth2))}
            near = spec_op[1] if spec_op[0] == "PICK_PLACE" else self.station
            col = cur_tab[i_tab]["colour"]
            j = L.follow(tab2, col, near)
            after = {"seen": j is not None, "perceived": None if j is None else
                     {k2: tab2[j][k2] for k2 in ("colour", "top", "x", "y", "yaw", "side") if k2 in tab2[j]}}
            if truth2 and k_sim is not None:
                tk_ = [t for t in truth2 if t["k"] == k_sim]
                if tk_:
                    after.update(true_top=int(tk_[0]["top"]), true_xy=[round(float(tk_[0]["x"]), 4), round(float(tk_[0]["y"]), 4)])
            orec["after"] = after
            ops.append(orec)
            verdict = L.met(goal, None if j is None else tab2[j], self.zone, len(ops))
            orec["verdict"] = verdict
            if verdict:
                stop = "done"
                break
            if j is None:
                stop = "lost_die"
                break
            if goal["kind"] == "turn":
                stop = "done"
                break
            if truth2:
                k_sim = truth_k(tab2, truth2, m2, j)
            cur_tab, cur_truth, cur_m, i_tab = tab2, truth2, m2, j
        rep = be.check(tk, {"goal": goal, "verdict": verdict, "stop": stop})
        ok = bool(rep["success"])
        if ok:
            cat = "success"
        elif stop == "no_goal":
            cat = "no_goal"
        elif row["target_ok"] is False:
            cat = "wrong_target"
        elif not row["goal_ok"]:
            cat = "wrong_goal"
        elif stop in ("no_plan",):
            cat = stop
        elif stop in ("done", "planner_says_done"):
            cat = "false_done"
        else:
            cat = stop or "other"
        if frames:
            idx = np.linspace(0, len(frames) - 1, min(8, len(frames))).astype(int)
            Image.fromarray(np.concatenate([frames[i] for i in idx], 1)).save(os.path.join(self.out, f"{tid}_{cat}.png"))
        row.update(success=ok, category=cat, stop=stop, verdict=verdict, n_ops=len(ops), ops=ops, looks=looks,
                   report=rep, steps=tr["steps"], wall_s=round(time.time() - ts, 1))
        res_f.write(json.dumps(row, default=jdefault) + "\n")
        res_f.flush()
        return row

    def run(self, tasks):
        res_f = open(os.path.join(self.out, "results.jsonl"), "a")
        counts, n_ok, n = {}, 0, 0
        for ti, tk in enumerate(tasks):
            row = self.run_task(ti, tk, res_f)
            if row is None:
                continue
            n += 1
            counts[row["category"]] = counts.get(row["category"], 0) + 1
            n_ok += row["success"]
            print(f"[loop] {ti + 1}/{len(tasks)} {tk['task_id']} ({tk['kind']}): {row['category']} | ops {row['n_ops']} | "
                  f"stop {row['stop']} | '{tk['instruction']}' | {row['wall_s']:.0f} s | running {n_ok}/{n}")
        json.dump({"variant": self.a.variant, "backend": self.be.name, "orient": self.a.orient, "n": n,
                   "success": n_ok, "categories": counts}, open(os.path.join(self.out, "summary.json"), "w"), indent=1)
        print(f"[loop] done: {n_ok}/{n} | {json.dumps(counts)} | {self.out}")
        return n_ok, n, counts
