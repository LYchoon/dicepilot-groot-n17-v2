"""Scripted IK expert for the canonical scene (the "IK Planner" of proposal 2.3): plans joint-target trajectories
from privileged simulator state. It is the data source for imitation learning, not the method that is evaluated.

  Level 1  pick the target die top-down and release it inside the target zone (dice_twin.tasks.plan_pick_place)
  Level 2  bring a chosen number to the top with TILT-RELEASE (TR): pick -> turn the die in the air so the wanted
           face points away from the robot -> tilt 60 deg at the flip station -> release, so that face comes up.
           A face in the wrist-roll dead zone (-y side) is first turned 90 deg with a pick-turn-place (PP); the
           bottom face takes two TRs. Ported from scripts/validation/dice_flip_six.py (docs/reports/
           Dice_Six_Face_Flip_v0.1.md), now for a multi-dice scene on the mat and with a finger-clearance check.
  Level 3  pose in slot P (choose_pose): tilt-releases until the goal number is on top, then one pick-turn-place
           (PP with a destination) that turns the goal front towards the robot and puts the die down in slot P.
           Scenario S6 adds deliberately wrong ops (wrong turn, missed placement, wrong flip, slip) and the
           expert re-plans from the true state; S0 / S5 hold the home pose (hold()).

Kinematics, IK and the trajectory containers come from src/dice_twin (pure torch). Everything is batched over the
B envs of the scene; an env that has nothing to do in a round is frozen at its current joints.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from dice_twin.control import PathSolver, Trajectory
from dice_twin.tasks import PickPlaceParams, Seq, arm_plane_dirs, plan_pick_place

from ..pose import front_turn, in_slot, pose_of
from ..tasks import PAN_AXIS
from ..scene.faces import FACE_NORMALS, quat_axis_angle, quat_mul, quat_rotate, top_face, yaw_of_die

UPZ = np.array([0.0, 0.0, 1.0])
# trajectory phase -> skill label (proposal Fig. 2.2: Grasp, Move, Place, Rotate, Flip)
PHASES = ["approach", "descend", "close", "squeeze", "lift", "transport", "lower", "release", "retreat", "settle",
          "carry", "turn", "tilt", "tip", "let_go", "withdraw", "rest_flip", "put_down", "open", "back_off",
          "rest_place", "home", "rest", "idle", "slip", "slip_wait"]
SKILLS = ["grasp", "move", "place", "rotate", "flip", "home", "stop"]
PHASE_SKILL = {"approach": "grasp", "descend": "grasp", "close": "grasp", "squeeze": "grasp", "lift": "grasp",
               "transport": "move", "lower": "place", "release": "place", "retreat": "place", "settle": "place",
               "carry": "move", "turn": "rotate", "tilt": "flip", "tip": "flip", "let_go": "flip", "withdraw": "flip",
               "rest_flip": "flip", "put_down": "place", "open": "place", "back_off": "place", "rest_place": "place",
               "home": "home", "rest": "home", "idle": "stop", "slip": "place", "slip_wait": "place"}
# names of the second half of a flip round, by op kind (the Seq pieces are shared by all envs)
TR_NAMES = {"carry": "carry", "tilt": "tilt", "lower": "tip", "release": "let_go", "withdraw": "withdraw",
            "settle": "rest_flip"}
PP_NAMES = {"carry": "turn", "tilt": "put_down", "lower": "put_down", "release": "open", "withdraw": "back_off",
            "settle": "rest_place"}
# a pick-place into slot P that turns the die less than this is labelled as a move, not a rotate
PPS_MOVE_DEG = 20.0
PPM_NAMES = {**PP_NAMES, "carry": "transport"}
# injected slip (scenario S6): carry part of the way, open the jaw, wait while the die drops
SLIP_NAMES = {"carry": "transport", "tilt": "slip", "lower": "slip_wait", "release": "slip_wait",
              "withdraw": "slip_wait", "settle": "slip_wait"}


def rotz_v(v, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


class Expert:
    def __init__(self, scene, tilt_deg=60.0, lift=0.045, carry_h=0.06, jaw_close=0.05, jaw_open=0.60, jaw_release=0.35,
                 t_home=1.5, t_rest=0.6, path_tol_mm=20.0):
        self.S, self.B, self.spec = scene, scene.n, scene.spec
        self.D, self.z0 = scene.spec.dice.size, scene.spec.surface_z
        self.solver = PathSolver()
        self.kin = self.solver.kin
        hq = scene.spec.robot.home_q
        self.home5 = torch.tensor([hq[:5]] * self.B, dtype=torch.float64)
        self.home_jaw = float(hq[5])
        self.st = np.asarray(scene.spec.workspace.flip_station, float)
        u, n = arm_plane_dirs(self.kin, self.st[None])
        self.u, self.n = u[0], n[0]          # outward direction at the station and its +90 deg normal
        self.tilt, self.lift, self.carry_h = tilt_deg, lift, carry_h
        # jaw_open: pre-grasp opening (checked against the neighbours); jaw_release: opening when letting go,
        # kept small so the jaw does not sweep into a neighbouring die (0.6 rad reaches 66 mm from the die centre)
        self.jaw_close, self.jaw_open, self.jaw_release = jaw_close, jaw_open, jaw_release
        self.t_home, self.t_rest, self.path_tol_mm = t_home, t_rest, path_tol_mm
        self.pp = PickPlaceParams(jaw_open=jaw_open, jaw_close=jaw_close)
        self.q_cmd = self.home5.clone()      # last commanded arm joints (B, 5) and jaw (B,)
        self.jaw_cmd = np.full(self.B, self.home_jaw)

    # ------------------------------------------------------------------ state
    def reset_cmd(self, q6=None):
        """call after teleporting the robot (default: home)."""
        if q6 is None:
            self.q_cmd, self.jaw_cmd = self.home5.clone(), np.full(self.B, self.home_jaw)
        else:
            q6 = torch.as_tensor(q6, dtype=torch.float64).reshape(self.B, 6)
            self.q_cmd, self.jaw_cmd = q6[:, :5].clone(), q6[:, 5].numpy().copy()

    def dice_state(self):
        return (self.S.die_pos().cpu().numpy().astype(float), self.S.die_quat().cpu().numpy().astype(float))

    def obstacles(self, P, Q, target):
        """other dice as oriented boxes for the finger clearance check: list of (B, 10)."""
        B, M = P.shape[:2]
        h = self.D / 2
        out = []
        for j in range(M - 1):
            arr = np.zeros((B, 10))
            for e in range(B):
                k = [i for i in range(M) if i != target[e]][j]
                arr[e] = [*P[e, k], h, h, h, *Q[e, k]]
            out.append(arr)
        return out

    def psi(self, q, f):
        """angle (deg, [0, 360)) of face f's normal, counter-clockwise from the station's outward direction."""
        m = quat_rotate(q, FACE_NORMALS[f])
        return math.degrees(math.atan2(float(m @ self.n), float(m @ self.u))) % 360.0

    def side_faces(self, q):
        return [f for f in FACE_NORMALS if abs(quat_rotate(q, FACE_NORMALS[f])[2]) < 0.5]

    def _roll_seed(self, envs, headings):
        """IK seeds (m, 1, 5): last commanded joints with Wrist_Roll set to what a top-down grasp with closing axis
        `heading` needs (about -94 deg + the heading's angle from -n), folded into the +-160 deg joint range."""
        a_n = math.degrees(math.atan2(-self.n[1], -self.n[0]))
        out = []
        for e, h in zip(envs, headings):
            r = -94.0 + wrap(math.degrees(math.atan2(h[1], h[0])) - a_n)
            if r < -160:
                r += 360.0
            if r > 160:
                r -= 360.0
            q = self.q_cmd[e].clone()
            q[4] = math.radians(max(-159.0, min(159.0, r)))
            out.append(q)
        return torch.stack(out)[:, None]

    # ------------------------------------------------------------------ trajectory helpers
    def freeze(self, tr: Trajectory, envs):
        """make the listed envs hold their current command for the whole trajectory."""
        envs = [int(e) for e in envs]
        if not envs:
            return
        pieces = []
        for name, T, Q, S, j0, j1 in tr.pieces:
            Q = Q.clone()
            j0 = np.broadcast_to(np.asarray(j0, float), (self.B,)).copy()
            j1 = np.broadcast_to(np.asarray(j1, float), (self.B,)).copy()
            for e in envs:
                Q[e] = self.q_cmd[e]
                j0[e] = j1[e] = self.jaw_cmd[e]
            pieces.append((name, T, Q, S, j0, j1))
        tr.pieces = pieces

    def add_home(self, tr: Trajectory, envs):
        """append 'home' (joint move to the home pose for the listed envs, the others wait) and a short 'rest'."""
        q0 = tr.last_q()
        j0 = np.broadcast_to(np.asarray(tr.last_jaw(), float), (self.B,)).copy()
        q1, j1 = q0.clone(), j0.copy()
        for e in envs:
            q1[e] = self.home5[e]
            j1[e] = self.home_jaw
        tr.add_joint("home", self.t_home, q0, q1, j0, j1)
        tr.add_hold("rest", self.t_rest, q1, j1, j1)

    def commit(self, tr: Trajectory):
        """remember the end of an executed trajectory as the new commanded pose."""
        self.q_cmd = tr.last_q().clone()
        self.jaw_cmd = np.broadcast_to(np.asarray(tr.last_jaw(), float), (self.B,)).copy()

    # ------------------------------------------------------------------ Level 1
    def plan_place(self, P, Q, target, place_xy, seed=0):
        """P (B, M, 3), Q (B, M, 4) dice poses; target (B,) die index; place_xy (B, 2) release point.
        Returns (traj without the home piece, info); info["feasible"] (B,) bool, info["pre_class"] the reason."""
        ar = np.arange(self.B)
        target = np.asarray(target, int)
        die_p = P[ar, target]
        yaw = np.array([yaw_of_die(Q[e, target[e]]) for e in range(self.B)])
        place = np.c_[np.asarray(place_xy, float).reshape(self.B, 2), np.full(self.B, self.z0 + self.D / 2)]
        tr, info = plan_pick_place(self.solver, die_p, yaw, place, prm=self.pp, q_home=self.q_cmd,
                                   obstacles=self.obstacles(P, Q, target), seed=seed, jaw_home=self.jaw_cmd)
        info["feasible"] = np.array([c is None for c in info["pre_class"]])
        rel = np.full(self.B, self.jaw_release)      # let go with the small opening (plan_pick_place uses jaw_open)
        tr.pieces = [(n, T, Qp, S, j0 if n == "release" else (rel if n in ("retreat", "settle") else j0),
                      rel if n in ("release", "retreat", "settle") else j1) for n, T, Qp, S, j0, j1 in tr.pieces]
        return tr, info

    # ------------------------------------------------------------------ Level 2
    def tr_feasible(self, Pt, Qt, faces, envs, obstacles=None):
        """Can face faces[i] of the die at (Pt[i], Qt[i]) be brought up with one TR? Checks the top-down grasp whose
        closing axis puts that face outward after the in-air turn: IK inside the joint limits (the wrist-roll limit
        is what fails) and fingers clear of the mat and of the other dice. Returns ok (m,), why (m,), roll_deg (m,)."""
        m = len(faces)
        xg = np.stack([rotz_v(-self.n, self.psi(Qt[i], faces[i])) for i in range(m)])
        q1, m1 = self.kin.ik(Pt - 0.004 * xg, np.tile(UPZ, (m, 1)), xg, jaw=0.6, restarts=16,
                             q_init=self._roll_seed(envs, xg))
        q6 = torch.cat([q1, torch.full((m, 1), self.jaw_open, dtype=torch.float64)], 1)
        tab, dbox = self.kin.clearance(q6, boxes=obstacles, table_z=self.z0)
        roll = np.degrees(q1[:, 4].numpy())
        ok, why = np.zeros(m, bool), [""] * m
        for i in range(m):
            if not (m1["pos_err"][i] < 1e-3 and m1["x_err_deg"][i] < 1.0 and m1["z_err_deg"][i] < 1.0):
                why[i] = "roll_limit" if abs(roll[i]) > 155 else "grasp_ik"
            elif tab[i] < -0.0005:
                why[i] = "collision_mat"
            elif dbox[i] < 0.0005:
                why[i] = "collision_dice"
            else:
                ok[i] = True
        return ok, why, roll

    def choose_flip(self, P, Q, target, goal, active=None):
        """Next op per env towards `goal` (B,) on top: ("TR", face) | ("PP", deg) | None when already done.
        Returns (specs, ops_left) where ops_left[e] is the predicted number of ops including this one
        (-1 = no feasible op)."""
        B = self.B
        target = np.asarray(target, int)
        active = np.ones(B, bool) if active is None else np.asarray(active, bool)
        obst = self.obstacles(P, Q, target)
        items = []                                   # (env, face, role)
        for e in range(B):
            if not active[e]:
                continue
            q = Q[e, target[e]]
            top, _ = top_face(q)
            if top == goal[e]:
                continue
            if goal[e] == 7 - top:                   # bottom: any side face first, the far one preferred
                for f in sorted(self.side_faces(q), key=lambda f: abs(wrap(self.psi(q, f)))):
                    items.append((e, f, "bottom"))
            else:
                items.append((e, int(goal[e]), "side"))
        specs, left = [None] * B, np.zeros(B, int)
        if not items:
            return specs, left
        env_i = np.array([it[0] for it in items])
        ok, why, _ = self.tr_feasible(P[env_i, target[env_i]], Q[env_i, target[env_i]], [it[1] for it in items], env_i,
                                      [o[env_i] for o in obst])
        for e in sorted(set(env_i.tolist())):
            mine = [i for i in range(len(items)) if items[i][0] == e]
            role = items[mine[0]][2]
            good = [i for i in mine if ok[i]]
            if role == "bottom":
                if good:
                    specs[e], left[e] = ("TR", items[good[0]][1]), 2
                else:
                    left[e] = -1
            elif good:
                specs[e], left[e] = ("TR", items[good[0]][1]), 1
            elif why[mine[0]] == "roll_limit":       # -y dead zone: turn the die a quarter first
                specs[e], left[e] = ("PP", 90.0), 2
            else:
                left[e] = -1
        return specs, left

    def plan_flip_round(self, P, Q, target, specs, dest=None):
        """One op per env (specs[e] = ("TR", face) | ("PP", deg) | None). Returns (traj, info); envs with no op or an
        infeasible op are frozen. info[e]: feasible, why, ik_err_mm, q_exp (expected die quaternion), kind.
        dest (B, 2): where a PP op puts the die down (default: the flip station); TR always uses the station."""
        B, kin, D = self.B, self.kin, self.D
        ar = np.arange(B)
        target = np.asarray(target, int)
        Pt, Qt = P[ar, target], Q[ar, target]
        obst = self.obstacles(P, Q, target)
        zdown = np.tile(UPZ, (B, 1))
        st_above = np.r_[self.st, self.z0 + D / 2 + self.carry_h]
        dst = np.tile(self.st, (B, 1)) if dest is None else np.asarray(dest, float).reshape(B, 2)
        dst_above = np.c_[dst, np.full(B, self.z0 + D / 2 + self.carry_h)]
        dst_place = np.c_[dst, np.full(B, self.z0 + D / 2 + 0.002)]
        xg, xf, rho = np.zeros((B, 3)), np.zeros((B, 3)), np.zeros(B)
        kind = [s[0] if s else None for s in specs]
        info = [{"feasible": s is not None, "why": "" if s is not None else "no_op", "spec": s, "kind": kind[e]}
                for e, s in enumerate(specs)]
        for e, s in enumerate(specs):
            if s is None:
                xg[e] = xf[e] = -self.n
            elif s[0] == "TR":
                rho[e] = -self.psi(Qt[e], s[1])       # CCW turn (deg) that takes the face to the outward direction
                xf[e] = -self.n
                xg[e] = rotz_v(-self.n, -rho[e])
            else:
                rho[e] = float(s[1])
                m1 = quat_rotate(Qt[e], FACE_NORMALS[1])
                if abs(m1[2]) > 0.5:
                    m1 = quat_rotate(Qt[e], FACE_NORMALS[2])
                m1[2] = 0.0
                xg[e] = m1 / np.linalg.norm(m1)
        # PP: of the four die-face headings keep the one whose grasp and final roll are inside the joint limits
        pp = [e for e in range(B) if kind[e] == "PP"]
        q_carry = {}
        if pp:
            cand = np.stack([[rotz_v(xg[e], 90.0 * k) for k in range(4)] for e in pp])            # (m, 4, 3)
            rep = np.repeat(pp, 4)
            q1, m1 = kin.ik(np.repeat(Pt[pp], 4, 0) - 0.004 * cand.reshape(-1, 3), np.tile(UPZ, (len(rep), 1)),
                            cand.reshape(-1, 3), jaw=0.6, restarts=16, q_init=self._roll_seed(rep, cand.reshape(-1, 3)))
            fin = np.stack([[rotz_v(c, rho[e]) for c in cand[i]] for i, e in enumerate(pp)])
            # moving the die to the destination swings the shoulder pan; the wrist roll must take that up as well:
            # world turn of the die = d(roll) - d(pan) (checked numerically on the Workshop chain)
            ang = lambda xy: math.degrees(math.atan2(xy[1] - PAN_AXIS[1], xy[0] - PAN_AXIS[0]))  # noqa: E731
            dpan = np.repeat([-wrap(ang(dst[e]) - ang(Pt[e])) for e in pp], 4)
            q6 = torch.cat([q1, torch.full((len(rep), 1), self.jaw_open, dtype=torch.float64)], 1)
            tab, dbox = kin.clearance(q6, boxes=[o[rep] for o in obst], table_z=self.z0)
            ok1 = ((m1["pos_err"] < 1e-3) & (m1["x_err_deg"] < 1) & (tab > -0.0005) & (dbox > 0.0005)).numpy()
            # a turn of more than 135 deg may also go the other way round (same final pose; only Level 3 asks
            # for such turns): two seeds per candidate. A quarter turn keeps its direction (kind "r" labels it).
            alt = np.where(np.abs(rho[rep]) > 135.0, rho[rep] - 360.0 * np.sign(rho[rep]), rho[rep])
            best = None
            for want in (rho[rep], alt):
                seeds = q1.clone()
                seeds[:, 0] += torch.tensor(np.radians(dpan))
                seeds[:, 4] += torch.tensor(np.radians(want + dpan))
                q2, m2 = kin.ik(dst_above[rep], np.tile(UPZ, (len(rep), 1)), fin.reshape(-1, 3),
                                q_init=seeds[:, None], jaw=0.2, restarts=0, iters=120)
                # the die turns by d(roll) - d(pan), not wrapped: a path that turns it by want -+ 360 is rejected.
                # Before 2026-11-20 this compared d(roll) alone with rho, which rejected most PPs whose die had to
                # travel (pan change), e.g. almost every quarter turn at the flip station in the v1 data.
                turn = np.degrees((q2[:, 4] - q1[:, 4]).numpy()) - np.degrees((q2[:, 0] - q1[:, 0]).numpy())
                ok = ok1 & ((m2["pos_err"] < 1.5e-3) & (m2["x_err_deg"] < 1)).numpy() & (np.abs(turn - want) < 15.0)
                sc = ok * 1000.0 + np.minimum(m1["limit_margin_deg"].numpy(), m2["limit_margin_deg"].numpy())
                if best is None:
                    best = [ok, sc, q2, turn]
                else:
                    use = sc > best[1]
                    best = [np.where(use, ok, best[0]), np.where(use, sc, best[1]),
                            torch.where(torch.as_tensor(use)[:, None], q2, best[2]), np.where(use, turn, best[3])]
            ok, sc, q2, turn = best
            for i, e in enumerate(pp):
                k = int(np.argmax(sc[i * 4:(i + 1) * 4]))
                xg[e], xf[e] = cand[i, k], fin[i, k]
                q_carry[e] = q2[i * 4 + k]
                info[e]["turn_deg"] = round(float(turn[i * 4 + k]), 1)      # as executed (may be rho -+ 360)
                if not ok[i * 4 + k]:
                    info[e].update(feasible=False, why="pp_ik")
        tr_ = [e for e in range(B) if kind[e] == "TR"]
        if tr_:
            ok, why, roll = self.tr_feasible(Pt[tr_], Qt[tr_], [specs[e][1] for e in tr_], tr_, [o[tr_] for o in obst])
            for i, e in enumerate(tr_):
                info[e]["grasp_roll_deg"] = round(float(roll[i]), 1)
                info[e]["turn_deg"] = round(float(wrap(rho[e])), 1)
                if not ok[i]:
                    info[e].update(feasible=False, why=why[i])
        act = np.array([i["feasible"] for i in info])
        for e in range(B):
            if not act[e]:
                kind[e] = None
                xg[e] = xf[e] = -self.n
        park = np.tile(np.r_[0.14, 0.0, self.z0 + 0.09], (B, 1))       # only solved for, never executed (frozen)
        on = np.array([k is not None for k in kind])[:, None]
        is_tr = np.array([k == "TR" for k in kind])[:, None]
        sel = lambda a, b: np.where(on, a, b)  # noqa: E731
        p_grasp = sel(Pt - 0.004 * xg, park)
        p_pre = sel(p_grasp + np.array([0, 0, 0.05]), park)
        p_lift = sel(Pt + np.array([0, 0, self.lift]), park)
        p_carry = sel(np.where(is_tr, np.tile(st_above, (B, 1)), dst_above), park)
        beta = math.radians(self.tilt)
        d = math.cos(beta) * np.array([0, 0, -1.0]) + math.sin(beta) * self.u      # finger direction when tilted
        low = D / 2 * (math.cos(beta) + math.sin(beta))                            # die centre height, low edge down
        p_tilt = np.r_[self.st, self.z0 + low + 0.002]
        p_a = np.where(is_tr, p_tilt + np.array([0, 0, 0.03]), sel(dst_above - [0, 0, 0.03], park))
        z_a = np.where(is_tr, np.tile(-d, (B, 1)), zdown)
        p_low = np.where(is_tr, np.tile(p_tilt, (B, 1)), sel(dst_place, park))
        p_wd = np.where(is_tr, np.tile(p_tilt + 0.04 * (-d) + np.array([0, 0, 0.02]), (B, 1)),
                        sel(dst_place + np.array([0, 0, 0.05]), park))
        seq = Seq(self.solver, B, q_home=self.q_cmd, jaw_home=self.jaw_cmd)
        seq.joint_to("approach", 1.5, p_pre, zdown, xg, jaw=np.full(B, self.jaw_open))
        seq.line_to("descend", 1.0, p_grasp)
        seq.hold("close", 0.6, jaw=np.where(act, self.jaw_close, self.jaw_open))
        seq.hold("squeeze", 0.3)
        seq.line_to("lift", 0.8, p_lift)
        seed = seq.q.clone()        # carry pose: TR ends at the bracket-up roll (about -94 deg), PP adds its turn
        for e in range(B):
            if kind[e] == "TR":
                seed[e, 4] = math.radians(-94.0)
            elif kind[e] == "PP":
                seed[e] = q_carry[e]            # the IK solution at the destination found above
        seq.joint_to("carry", 1.6, p_carry, zdown, xf, q_seed=seed[:, None])
        seq.line_to("tilt", 1.5, p_a, z=z_a, x=xf)
        seq.line_to("lower", 0.8, p_low)
        seq.hold("release", 0.5, jaw=np.full(B, self.jaw_release))
        seq.line_to("withdraw", 0.8, p_wd)
        seq.hold("settle", 1.2)
        for e in range(B):
            info[e]["ik_err_mm"] = round(float(seq.err_mm[e]), 2)
            # closing-axis heading of the grasp (deg, world); 2026-11-23 teacher labels (scripts/data/teacher_labels.py)
            info[e]["grasp_heading_deg"] = round(math.degrees(math.atan2(xg[e][1], xg[e][0])), 3)
            if info[e]["feasible"] and seq.err_mm[e] > self.path_tol_mm:
                info[e].update(feasible=False, why="ik_path")
            q2 = quat_mul(quat_axis_angle(UPZ, math.radians(rho[e])), Qt[e])
            if kind[e] == "TR":
                q2 = quat_mul(quat_axis_angle(self.n, -math.pi / 2), q2)
            info[e]["q_exp"] = q2 if kind[e] is not None else Qt[e]
        self.freeze(seq.tr, [e for e in range(B) if not info[e]["feasible"]])
        return seq.tr, info

    # ------------------------------------------------------------------ Level 3
    def choose_pose(self, P, Q, target, goal_top, goal_front, slot_xy, active=None):
        """Next op per env towards the Level 3 goal (goal_top up, goal_front towards the robot, die squared in slot
        P): flips first (choose_flip, which may start with a quarter-turn PP at the station for the -y dead zone),
        then ("PP", rho) put down at slot_xy[e] with rho = the turn that brings goal_front to the front.
        Returns (specs, left, dest): left[e] = predicted ops including this one (0 = done, -1 = no feasible op),
        dest (B, 2) = put-down point of PP ops (slot_xy for the final op, the station otherwise)."""
        B = self.B
        target = np.asarray(target, int)
        active = np.ones(B, bool) if active is None else np.asarray(active, bool)
        specs, left = self.choose_flip(P, Q, target, np.asarray(goal_top, int), active)
        specs, left = list(specs), np.asarray(left, int).copy()
        dest = np.tile(self.st, (B, 1)).astype(float)
        for e in range(B):
            if not active[e]:
                continue
            if specs[e] is not None or left[e] < 0:
                if left[e] > 0:
                    left[e] += 1                     # the final pick-turn-place into P
                continue
            q, p = Q[e, target[e]], P[e, target[e]]
            chk = in_slot(self.spec, p, yaw_of_die(q))
            if chk["in_slot"] and chk["yaw_ok"] and pose_of(q)[1] == int(goal_front[e]):
                continue                             # done
            specs[e], left[e] = ("PP", float(front_turn(q, int(goal_front[e])))), 1
            dest[e] = np.asarray(slot_xy[e], float)
        return specs, left, dest

    def make_slip(self, tr: Trajectory, envs, frac=0.5):
        """Injected slip (scenario S6) for the listed envs of a PP round: carry only `frac` of the way, then open the
        jaw to jaw_release there (the die drops about 5 cm) and hold that pose for the rest of the round. Label the
        phases with phase_label(name, "SLIP")."""
        envs = [int(e) for e in envs]
        if not envs:
            return tr
        names = [p[0] for p in tr.pieces]
        i0 = names.index("carry")
        pieces, q_mid = list(tr.pieces), {}
        for i, (name, T, Qp, S, j0, j1) in enumerate(pieces):
            if i < i0:
                continue
            Qp = Qp.clone()
            j0 = np.broadcast_to(np.asarray(j0, float), (self.B,)).copy()
            j1 = np.broadcast_to(np.asarray(j1, float), (self.B,)).copy()
            for e in envs:
                if i == i0:
                    q_mid[e] = Qp[e, 0] + frac * (Qp[e, -1] - Qp[e, 0])
                    Qp[e] = torch.stack([Qp[e, 0], q_mid[e]], 0) if Qp.shape[1] == 2 else \
                        torch.stack([Qp[e, 0] + (q_mid[e] - Qp[e, 0]) * float(k) / (Qp.shape[1] - 1)
                                     for k in range(Qp.shape[1])], 0)
                    j0[e] = j1[e] = self.jaw_close
                else:
                    Qp[e] = q_mid[e].expand_as(Qp[e])
                    j0[e] = self.jaw_close if i == i0 + 1 else self.jaw_release
                    j1[e] = self.jaw_release
            pieces[i] = (name, T, Qp, S, j0, j1)
        tr.pieces = pieces
        return tr

    def hold(self, name, T):
        """trajectory that keeps the last command for T seconds (scenarios S0 / S5: the arm stays at home)."""
        tr = Trajectory(self.B)
        tr.add_hold(name, T, self.q_cmd.clone(), self.jaw_cmd.copy(), self.jaw_cmd.copy())
        return tr

    # ------------------------------------------------------------------ labels
    @staticmethod
    def phase_label(piece_name, kind=None):
        """per-env phase name: the pieces of a flip round are shared, the second half is named by the env's op.
        kind: "TR" | "PP" (turn) | "PPM" (put down in slot P with a small turn: a move) | "SLIP"."""
        names = {"TR": TR_NAMES, "PP": PP_NAMES, "PPS": PP_NAMES, "PPM": PPM_NAMES, "SLIP": SLIP_NAMES}.get(kind)
        return names.get(piece_name, piece_name) if names else piece_name
