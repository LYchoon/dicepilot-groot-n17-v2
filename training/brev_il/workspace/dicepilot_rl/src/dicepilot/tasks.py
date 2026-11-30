"""Level 1 / 2 / 3 task definitions on the canonical scene: layout sampling, task sampling, success checks.
Pure numpy (no Isaac, no torch), so the same code runs in data collection, policy evaluation and unit tests.

  Level 1  Find & Place   "Pick the red die and place it in the target zone."
  Level 2  Reorient       "Flip the blue die so that 6 is on top."
  Level 3  Pose & Place   "Put the red die in slot P with 5 on top and 3 facing the robot."  Scenario kinds S0-S6
                          (dicepilot.pose, docs/Pose_Scenarios_Data_Plan_v0.1.md), with 1-5 dice on the mat; dice
                          that an episode does not use are parked outside the lightbox (Task.present).

The instruction names the target die by colour, by the number on its top face, or by both; the sampler only
uses a description that fits exactly one die in the scene.
"""
from __future__ import annotations

import dataclasses as dc
import math

import numpy as np

from . import pose as P
from .scene.faces import FACE_NORMALS, footprint_xy, quat_for_top, quat_rotate, slot_faces, top_face, yaw_of_die
from .scene.spec import SceneSpec

PAN_AXIS = (-0.0269, 0.0208)      # shoulder pan axis in env-local xy (from the Workshop USD chain)
REACH_R = (0.140, 0.240)          # top-down grasp reach from the pan axis (docs/reports/Dice_Digital_Twin_Grasp)
REFER_BY = ("colour", "number", "colour_number")


@dc.dataclass
class Task:
    level: int                    # 1, 2 or 3
    target: int                   # die index; -1 = the described die is absent (scenario S5)
    colour: str
    refer_by: str                 # how the instruction names the target: colour | number | colour_number
    start_top: int                # number on the target's top face at reset (S5: the number the description uses)
    goal_face: int | None = None  # Level 2 / 3: number that must end on top
    place_xy: tuple | None = None  # Level 1: release point of the scripted expert inside the zone
    turn_deg: float | None = None  # rotate-only episodes: yaw change (deg, + = counter-clockwise from above); the
    #                                top face must stay (goal_face = start_top)
    goal_front: int | None = None  # Level 3: number that must face the robot (-x)
    scenario: str | None = None    # Level 3: S0 S1 S2 S4 S5 S6 (dicepilot.pose.SCENARIOS)
    present: list | None = None    # dice on the mat (indices); None = all; the others are parked off the mat
    start_front: int | None = None  # Level 3: number facing the robot at reset
    slot_xy: tuple | None = None   # Level 3: release point of the scripted expert in slot P
    error: str | None = None       # S6: injected error (dicepilot.pose.ERRORS)

    def to_dict(self):
        return dc.asdict(self)


def _sat_overlap(a, b, gap):
    for poly in (a, b):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            pa, pb = a @ n, b @ n
            if pa.max() + gap < pb.min() or pb.max() + gap < pa.min():
                return False
    return True


def in_reach(x, y):
    r = math.hypot(x - PAN_AXIS[0], y - PAN_AXIS[1])
    return REACH_R[0] <= r <= REACH_R[1]


def park_pose(spec: SceneSpec, k: int):
    """(x, y, yaw, top) of unused die k: on the floor outside the lightbox's +y wall (out of every camera view)."""
    ws = spec.workspace
    return (float(ws.park_x[0] + k * ws.park_x[1]), float(ws.park_y), 0.0, 1)


def park_z(spec: SceneSpec):
    return spec.lightbox.floor_top_z + spec.dice.size / 2


def sample_layout(spec: SceneSpec, rng: np.random.Generator, n_dice: int, level: int, target: int, restarts=200,
                  tries=400, present=None, slot_pose=None):
    """Random resting poses [(x, y, yaw_deg, top)] for n_dice dice: inside the workspace and the arm's reach, off the
    zone tape, min_gap apart (target_gap around the target so the fingers fit); for Level 2 the flip station is
    kept clear of the other dice. Yaw is uniform over the full turn and the top face uniform over 1-6.
    Level 3: the station is kept clear as for Level 2; present = the dice on the mat (others get park_pose; the
    target, if >= 0, must be one of them); slot_pose = a top number puts the target in slot P with that face up and
    its sides squared to the slot (yaw a multiple of 90 deg +- 5 deg, scenario S0); dice start at y >=
    workspace.side_view_min_y, where the side camera sees them past the arm at home.
    No die starts on the zone tape or on the slot P tape (all levels)."""
    ws, d = spec.workspace, spec.dice.size
    tapes = []
    for fp in (spec.zone.footprint(ws.zone_margin), spec.slot.footprint(ws.zone_margin)):
        fx0, fx1, fy0, fy1 = fp
        tapes.append(np.array([[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]]))
    y_min = ws.side_view_min_y if level >= 3 else -math.inf
    st = np.asarray(ws.flip_station)
    present = list(range(n_dice)) if present is None else [int(k) for k in present]
    order = ([target] if target in present else []) + [k for k in present if k != target]
    for _ in range(restarts):
        out, polys = {k: park_pose(spec, k) for k in range(n_dice) if k not in present}, {}
        for k in order:
            if k == target and slot_pose is not None:
                j = spec.slot.place_jitter
                x = float(spec.slot.centre[0] + rng.uniform(-j, j))
                y = float(spec.slot.centre[1] + rng.uniform(-j, j))
                yaw = float(90.0 * rng.integers(-1, 3) + rng.uniform(-5.0, 5.0))
                out[k] = (x, y, yaw, int(slot_pose))
                polys[k] = footprint_xy(x, y, yaw, d)
                continue
            for _ in range(tries):
                x, y = rng.uniform(*ws.dice_x), rng.uniform(*ws.dice_y)
                yaw = rng.uniform(-180.0, 180.0)
                if not in_reach(x, y) or y < y_min:
                    continue
                p = footprint_xy(x, y, yaw, d)
                if any(_sat_overlap(p, t, 0.0) for t in tapes):
                    continue
                if level >= 2 and k != target and math.hypot(x - st[0], y - st[1]) < ws.station_clear:
                    continue
                if any(_sat_overlap(p, q, ws.target_gap if target in (k, j) else ws.min_gap) for j, q in polys.items()):
                    continue
                out[k] = (float(x), float(y), float(yaw), int(rng.integers(1, 7)))
                polys[k] = p
                break
            else:
                break               # dead end: start the whole layout again
        if len(out) == n_dice:
            return [out[k] for k in range(n_dice)]
    raise RuntimeError("could not place all dice")


def die_quat(layout_entry):
    _, _, yaw, top = layout_entry
    return quat_for_top(top, yaw)


def unique_descriptions(colours, tops, k):
    """which of REFER_BY single out die k."""
    ok = []
    if sum(c == colours[k] for c in colours) == 1:
        ok.append("colour")
    if sum(t == tops[k] for t in tops) == 1:
        ok.append("number")
    if sum(c == colours[k] and t == tops[k] for c, t in zip(colours, tops)) == 1:
        ok.append("colour_number")
    return ok


def sample_task(spec: SceneSpec, rng: np.random.Generator, level: int, n_dice: int, refer_weights=(0.5, 0.2, 0.3),
                target=None, max_tries=200):
    """Returns (task, layout). The target is uniform over the dice; refer_by is drawn from the descriptions that are
    unique in this layout with refer_weights (colour, number, colour_number)."""
    colours = [spec.dice.colours[k % len(spec.dice.colours)] for k in range(n_dice)]
    for _ in range(max_tries):
        k = int(rng.integers(n_dice)) if target is None else target
        layout = sample_layout(spec, rng, n_dice, level, k)
        tops = [l[3] for l in layout]
        ok = unique_descriptions(colours, tops, k)
        if not ok:
            continue
        w = np.array([refer_weights[REFER_BY.index(r)] for r in ok], float)
        refer = ok[int(rng.choice(len(ok), p=w / w.sum()))]
        task = Task(level=level, target=k, colour=colours[k], refer_by=refer, start_top=tops[k])
        if level == 1:
            # release point: anywhere that leaves the whole die inside the tape for any yaw, with 4 mm to spare
            h = spec.zone.inner / 2 - spec.dice.size * math.sqrt(2) / 2 - 0.004
            task.place_xy = (float(spec.zone.centre[0] + rng.uniform(-h, h)), float(spec.zone.centre[1] + rng.uniform(-h, h)))
        else:
            task.goal_face = int(rng.choice([f for f in range(1, 7) if f != tops[k]]))
        return task, layout
    raise RuntimeError("no layout with a unique target description")


def _absent_description(spec, rng, colours_present, tops_present, refer_weights):
    """(refer_by, colour, number) of a description that fits no die on the mat (scenario S5). Colours come from the
    scene's colour set only, so "absent" cannot be told from the colour word alone."""
    opts = {}
    gone = [c for c in spec.dice.colours if c not in colours_present]
    if gone:
        opts["colour"] = lambda: (str(rng.choice(gone)), int(rng.integers(1, 7)))
    free = [n for n in range(1, 7) if n not in tops_present]
    if free:
        opts["number"] = lambda: (str(rng.choice(sorted(set(spec.dice.colours)))), int(rng.choice(free)))

    def colour_number():
        c = str(rng.choice(sorted(set(colours_present))))
        shown = {t for cc, t in zip(colours_present, tops_present) if cc == c}
        return c, int(rng.choice([n for n in range(1, 7) if n not in shown]))
    opts["colour_number"] = colour_number
    names = [r for r in REFER_BY if r in opts]
    w = np.array([refer_weights[REFER_BY.index(r)] for r in names], float)
    refer = names[int(rng.choice(len(names), p=w / w.sum()))]
    c, n = opts[refer]()
    return refer, c, n


def sample_pose_task(spec: SceneSpec, rng: np.random.Generator, scenario: str, n_dice: int, n_present=None,
                     refer_weights=(0.5, 0.2, 0.3), cam_pos=None, max_tries=200):
    """Level 3 (task, layout) for one scenario kind: S0 S1 S2 S4 S5 S6 (dicepilot.pose). n_present dice are on the
    mat (default all), drawn at random from the n_dice of the scene; the rest are parked.
      S0  the target sits in slot P (squared, +-2 mm) and the goal is its current pose
      S1  goal top face visible from the side camera (cam_pos, default its nominal mount) at reset; the goal pose
          differs from the current one (this includes "same top, other front" = a pure turn)
      S2  goal top face hidden from the side camera (bottom, or a side face turned away)
      S4  goal = current pose, die outside P (position only)
      S5  the description fits no die on the mat (target = -1); goal drawn from all 24 poses
      S6  goal drawn like S1 or S2 (half each); the collector injects the error
    The collector re-labels S1 / S2 from the settled first frame (pose.visible_faces with the episode's camera)."""
    if scenario not in P.EPISODE_KINDS:
        raise ValueError(scenario)
    colours = [spec.dice.colours[k % len(spec.dice.colours)] for k in range(n_dice)]
    n_present = n_dice if n_present is None else int(n_present)
    cam = spec.cameras["side"].pos if cam_pos is None else cam_pos
    nb = spec.dice.numbering
    j = spec.slot.place_jitter
    for _ in range(max_tries):
        present = sorted(int(k) for k in rng.choice(n_dice, n_present, replace=False))
        slot_xy = (float(spec.slot.centre[0] + rng.uniform(-j, j)), float(spec.slot.centre[1] + rng.uniform(-j, j)))
        if scenario == "S5":
            layout = sample_layout(spec, rng, n_dice, 3, -1, present=present)
            refer, c, n = _absent_description(spec, rng, [colours[k] for k in present],
                                              [layout[k][3] for k in present], refer_weights)
            poses = [(t, f) for t in range(1, 7) for f in range(1, 7) if f not in (t, 7 - t)]
            gt, gf = poses[int(rng.integers(len(poses)))]
            return Task(level=3, target=-1, colour=c, refer_by=refer, start_top=n, goal_face=gt, goal_front=gf,
                        scenario=scenario, present=present, slot_xy=slot_xy), layout
        k = int(rng.choice(present))
        layout = sample_layout(spec, rng, n_dice, 3, k, present=present,
                               slot_pose=int(rng.integers(1, 7)) if scenario == "S0" else None)
        ok = unique_descriptions([colours[i] for i in present], [layout[i][3] for i in present], present.index(k))
        if not ok:
            continue
        w = np.array([refer_weights[REFER_BY.index(r)] for r in ok], float)
        refer = ok[int(rng.choice(len(ok), p=w / w.sum()))]
        q = die_quat(layout[k])
        st_top, st_front = P.pose_of(q, nb)
        if scenario in ("S0", "S4"):
            goal = (st_top, st_front)
        else:
            vis = P.visible_faces(q, (layout[k][0], layout[k][1], spec.die_rest_z), cam, numbering=nb)
            want = scenario if scenario in ("S1", "S2") else ("S1" if rng.random() < 0.5 else "S2")
            cands = [(t, f) for t in range(1, 7) for f in range(1, 7) if f not in (t, 7 - t)
                     and (t, f) != (st_top, st_front) and (t in vis) == (want == "S1")]
            if not cands:
                continue
            goal = cands[int(rng.integers(len(cands)))]
        return Task(level=3, target=k, colour=colours[k], refer_by=refer, start_top=st_top, goal_face=goal[0],
                    goal_front=goal[1], scenario=scenario, present=present, start_front=st_front,
                    slot_xy=slot_xy), layout
    raise RuntimeError(f"no {scenario} task found")


# ------------------------------------------------------------------------------------------------ success checks
def yaw_change(q0, q1) -> float:
    """Rotation of a die about world z between two resting poses (deg, in [-180, 180)), read from the heading of a
    face that is on the side in q0. Meaningful when the same face is up in both poses."""
    for n in FACE_NORMALS.values():
        a = quat_rotate(q0, n)
        if abs(a[2]) < 0.5:
            b = quat_rotate(q1, n)
            d = math.degrees(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0]))
            return (d + 180.0) % 360.0 - 180.0
    return 0.0


def _others_ok(task, pos, quat, pos0, quat0, move_tol, report):
    moved, turned = 0.0, []
    for k in range(len(pos)):
        if k == task.target:
            continue
        moved = max(moved, float(np.linalg.norm(np.asarray(pos[k]) - np.asarray(pos0[k]))))
        if top_face(quat[k])[0] != top_face(quat0[k])[0]:
            turned.append(k)
    report["others_max_move_mm"] = round(moved * 1e3, 2)
    report["others_turned"] = turned
    return moved <= move_tol and not turned


def check_success(spec: SceneSpec, task: Task, pos, quat, pos0, quat0, max_speed, max_ang_speed, grip_dist, jaw,
                  speed_tol=0.005, ang_tol=0.2, tilt_tol=5.0, move_tol=0.005, release_dist=0.04, jaw_open=None,
                  turn_tol=15.0):
    """Physical acceptance of one episode from simulator state.
    pos / quat: (M, 3) / (M, 4) final die poses (env-local); pos0 / quat0: poses at reset.
    max_speed / max_ang_speed: largest die speed (m/s, rad/s) over the final 0.5 s; grip_dist: distance from the
    gripper's grip point to the target die centre (m); jaw: final jaw angle (rad, informative).
    Returns a report dict with "success" and the individual checks.
    Level 3 with target -1 (S5, absent): success = no die moved or turned and all at rest."""
    k = task.target
    if task.level == 3 and k < 0:
        r = {"level": 3, "scenario": task.scenario, "max_speed_mm_s": round(float(max_speed) * 1e3, 2),
             "max_ang_speed": round(float(max_ang_speed), 3), "jaw_rad": round(float(jaw), 3)}
        r["at_rest"] = bool(max_speed < speed_tol and max_ang_speed < ang_tol)
        r["others_ok"] = _others_ok(task, pos, quat, pos0, quat0, move_tol, r)
        r["success"] = bool(r["at_rest"] and r["others_ok"])
        return r
    top, tilt = top_face(quat[k])
    z_err = float(pos[k][2] - spec.die_rest_z)
    r = {"level": task.level, "final_top": int(top), "tilt_deg": round(tilt, 2), "z_err_mm": round(z_err * 1e3, 2),
         "max_speed_mm_s": round(float(max_speed) * 1e3, 2), "max_ang_speed": round(float(max_ang_speed), 3),
         "grip_dist_mm": round(float(grip_dist) * 1e3, 1), "jaw_rad": round(float(jaw), 3)}
    r["flat"] = bool(tilt < tilt_tol and abs(z_err) < 0.003)
    r["at_rest"] = bool(max_speed < speed_tol and max_ang_speed < ang_tol)
    r["released"] = bool(grip_dist > release_dist)
    r["others_ok"] = _others_ok(task, pos, quat, pos0, quat0, move_tol, r)
    if task.level == 1:
        corners = footprint_xy(float(pos[k][0]), float(pos[k][1]), yaw_of_die(quat[k]), spec.dice.size)
        r["in_zone"] = bool(all(spec.zone.inside(x, y) for x, y in corners))
        c = spec.zone.centre
        r["zone_offset_mm"] = [round((float(pos[k][0]) - c[0]) * 1e3, 1), round((float(pos[k][1]) - c[1]) * 1e3, 1)]
        goal = r["in_zone"]
    elif task.level == 3:
        front = int(slot_faces(quat[k])[2])
        r.update(scenario=task.scenario, goal_face=task.goal_face, goal_front=task.goal_front, final_front=front)
        r["face_ok"] = bool(top == task.goal_face)
        r["front_ok"] = bool(front == task.goal_front)
        r.update(P.in_slot(spec, pos[k], yaw_of_die(quat[k])))
        goal = r["face_ok"] and r["front_ok"] and r["in_slot"] and r["yaw_ok"]
    else:
        r["goal_face"] = task.goal_face
        r["face_ok"] = bool(top == task.goal_face)
        m = spec.mat
        r["on_mat"] = bool(m.x_range[0] < pos[k][0] < m.x_range[1] and m.y_range[0] < pos[k][1] < m.y_range[1])
        goal = r["face_ok"] and r["on_mat"]
        if task.turn_deg is not None:
            turned = yaw_change(quat0[k], quat[k])
            err = (turned - task.turn_deg + 180.0) % 360.0 - 180.0
            r["turn_deg"], r["turned_deg"], r["turn_err_deg"] = task.turn_deg, round(turned, 1), round(err, 1)
            r["turn_ok"] = bool(abs(err) < turn_tol)
            goal = goal and r["turn_ok"]
    r["success"] = bool(goal and r["flat"] and r["at_rest"] and r["released"] and r["others_ok"])
    return r
