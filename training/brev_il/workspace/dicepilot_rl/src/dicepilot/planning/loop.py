"""Whole loop, System 2 side (docs/Whole_Loop_Plan_v0.1.md): the instruction -> a goal on one die of the perceived
dice table, the VLM prompts for the goal and for reading a die, and the checks after an op. Pure python + numpy.

Dice table (from the camera, or from the simulator for the oracle variant): a list of
  {"colour": str, "top": int | None, "x": m, "y": m, "yaw": deg (mod 90)}
Goal (what the planner works towards):
  {"die": index in the table, "kind": "zone" | "top" | "turn", "face": int (top), "turn_deg": +-90 (turn, + = CCW)}

The goal language extends the decomposition study's DSL (dicepilot.planning.prompts, variant dsl: 80 % with the
code planner) by the two Level 1 / rotate goals and by naming a die by its top number; one die per instruction.
"""
from __future__ import annotations

import json
import math

COLOURS = ("red", "yellow", "green", "blue", "natural")
COLOUR_WORDS = {"natural": "natural", "wood": "natural", "wooden": "natural", "plain": "natural", "unpainted": "natural",
                "beige": "natural", "brown": "natural"}

DSL_LOOP_V1 = (
    "Translate the instruction for a robot arm into JSON for a planner. Do not solve the task.\n"
    "{\"die\": DIE, \"goal\": GOAL}\n"
    "DIE = {\"colour\": \"red|yellow|green|blue|natural\" or null, \"top\": number or null, "
    "\"position\": \"left|right|front|back\" or null}\n"
    "  colour: \"natural\" is the plain, unpainted wooden die.\n"
    "  top: only the number the die shows on top NOW, when the instruction uses it to pick the die out (\"the die "
    "showing 3\", \"the blue die with 3 on top\"). Not the number it should end with.\n"
    "  position: only when the instruction tells two dice of the same colour apart by where they lie.\n"
    "GOAL is one of:\n"
    "  {\"zone\": true}                  the die ends inside the target zone\n"
    "  {\"top\": 6}                      the die ends with this number on top\n"
    "  {\"turn\": \"clockwise\"}           a quarter turn seen from above (or \"counterclockwise\"); the top stays\n"
    "Instruction: \"{s}\"\nOutput only the JSON.")
# Version 2 (2026-11-22 20:10, after the text check of version 1 on the frozen instructions: 35/50 English, 43/50
# Chinese; misses: "block" not read as a die -> DIE null, and the goal number copied into DIE.top). Tuned on the
# training wordings of the instruction bank (scripts/eval/loop_system2_check.py --split train), not on the frozen ones.
DSL_LOOP = (
    "Translate the instruction for a robot arm into JSON for a planner. Do not solve the task.\n"
    "The table has five dice. The instruction may call a die a die, a block or a cube; it always means one die.\n"
    "Answer: {\"die\": DIE, \"goal\": GOAL}. DIE is always an object.\n"
    "DIE = {\"colour\": \"red|yellow|green|blue|natural\" or null, \"top\": number or null, "
    "\"position\": \"left|right|front|back\" or null}\n"
    "  colour: \"natural\" is the plain, unpainted wooden die.\n"
    "  top: fill it ONLY when the instruction picks the die out by the number it shows on top NOW (\"the die showing "
    "3\", \"the blue die with 3 up\", \"the die that has three on top\"). The number the die should END with belongs "
    "to GOAL only; never copy it into DIE.\n"
    "  position: only when the instruction tells two dice of the same colour apart by where they lie.\n"
    "GOAL is one of:\n"
    "  {\"zone\": true}                  the die is moved into the target zone (also called square, frame, marked "
    "area, goal area)\n"
    "  {\"top\": 6}                      the die ends with this number on top (flip it, tip it over, turn it, make it "
    "show 6)\n"
    "  {\"turn\": \"clockwise\"}           a quarter turn (90 degrees) seen from above, or \"counterclockwise\"; the "
    "top stays\n"
    "Examples:\n"
    "  \"Flip the red die so that 2 is on top.\" -> {\"die\": {\"colour\": \"red\", \"top\": null, \"position\": null}, "
    "\"goal\": {\"top\": 2}}\n"
    "  \"Put the die showing 4 in the target zone.\" -> {\"die\": {\"colour\": null, \"top\": 4, \"position\": null}, "
    "\"goal\": {\"zone\": true}}\n"
    "  \"Turn the blue die with 5 up a quarter turn clockwise.\" -> {\"die\": {\"colour\": \"blue\", \"top\": 5, "
    "\"position\": null}, \"goal\": {\"turn\": \"clockwise\"}}\n"
    "Instruction: \"{s}\"\nOutput only the JSON.")

READ_DIE = (
    "Two pictures of the same small wooden die (a cube about 3 cm wide) on a black mat. First: the die cut out of a "
    "photo, everything else grey. Second: its top face seen from straight above (it may be rotated). The die is "
    "painted red, yellow, green or blue, or is plain natural wood, and each face has a printed number from 1 to 6. "
    "What is the die's colour, and which number is on its top face? Output only JSON: "
    "{\"color\": \"<red|yellow|green|blue|natural>\", \"top\": <1-6>}.")

# Side-face read (docs/Real_Arm_Port_Plan_v0.1.md R0 item 3): which face points where is the one part of the sim loop
# that came from the simulator. The real loop sees the face that points towards the side camera, rectified with the
# fitted pose (perception_server.side_face); top + that face + the numbering ("cw") fix the orientation.
# Measured 2026-11-24 on the first looks of the 50 loop tasks (250 dice, scripts/eval/side_read_check.py):
#   READ_SIDE on [grey crop, side], free text: 156 / 250 (the VLM mostly answered the TOP number, shown in the crop)
#   SIDE_PROMPT on [side] alone, next-token probabilities of 1..6, the 4 numbers possible with the top:   191 / 250
#     + log-probabilities summed over the 4 turns of the image ("rot4"):                                   219 / 250
#     each candidate scored on the turn that puts its own numeral upright ("upright", sim texture rule):   231 / 250
READ_SIDE = (
    "Two pictures of the same small wooden die (a cube about 3 cm wide) on a black mat. First: the die cut out of a "
    "photo, everything else grey. Second: ONE of its side faces seen straight on (the number on it may be rotated or "
    "upside down). Each face has a printed number from 1 to 6. Which number is printed on the face in the second "
    "picture? Output only JSON: {\"side\": <1-6>}.")
SIDE_PROMPT = (
    "The picture shows one face of a small wooden die (a cube about 3 cm wide), seen straight on. A number from 1 "
    "to 6 is printed on it; the picture may be rotated or upside down. Which number is it? Answer with the digit "
    "only.")
SIDE_LABELS = ["1", "2", "3", "4", "5", "6", "7", "9"]


def side_logprobs(logits):
    """(n, 8) logits over SIDE_LABELS -> (n, 6) log-probabilities of 1..6 (9 counted as 6, 7 as 1)."""
    import numpy as np
    z = np.asarray(logits, np.float64)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    p6 = p[:, :6].copy()
    p6[:, 5] += p[:, 7]
    p6[:, 0] += p[:, 6]
    return np.log(p6 + 1e-12)


def upright_turn(top, side, heading_deg):
    """k such that numpy.rot90(rectified side image, k) shows the numeral of `side` upright, for the orientation that
    top + side + heading imply (sim texture rule dicepilot.scene.faces.FACE_UP; to be checked on the real dice, R2)."""
    import numpy as np
    from ..scene.faces import FACE_UP, quat_rotate
    q = quat_from_top_side(top, side, heading_deg)
    if q is None:
        return 0
    up = quat_rotate(q, FACE_UP[side])
    h = math.radians(heading_deg)
    right = np.array([-math.sin(h), math.cos(h), 0.0])
    return int(round(math.degrees(math.atan2(float(up @ right), float(up[2]))) / 90.0)) % 4


def choose_side(lps, top, heading_deg, method="upright"):
    """the side number from the (4, 6) log-probabilities of the image turned by rot90 k = 0..3: among the numbers
    possible with `top` (all six when top is unknown); "rot4" sums the four turns, "upright" scores each candidate
    on its own upright turn. None when nothing is possible."""
    import numpy as np
    lps = np.asarray(lps, float)
    cand = [f for f in range(1, 7) if top is None or f not in (top, 7 - top)]
    if not cand:
        return None
    if method == "upright" and top is not None:
        return max(cand, key=lambda f: lps[upright_turn(top, f, heading_deg), f - 1])
    tot = lps.sum(0)
    return max(cand, key=lambda f: tot[f - 1])


def parse_side(text: str):
    """the number of a READ_SIDE answer (None when it cannot be read); 9 -> 6 and 7 -> 1 as parse_read."""
    o = last_json(text, "side") or last_json(text, "top") or {}
    try:
        t = int(o.get("side", o.get("top")))
        t = {9: 6, 7: 1}.get(t, t)
        return t if 1 <= t <= 6 else None
    except (TypeError, ValueError):
        return None


def quat_from_top_side(top, side, heading_deg):
    """orientation (w, x, y, z) of a die resting flat with `top` up and `side` on the face whose outward normal has
    world heading `heading_deg` (deg, counter-clockwise from +x); None when the pair is impossible on one die (equal
    or opposite faces) or a number is missing. Uses the scene's numbering (spec.DiceSpec.numbering, "cw" = the real
    wooden dice)."""
    from ..scene.faces import quat_axis_angle, quat_for_top, quat_mul
    if top is None or side is None or side in (top, 7 - top):
        return None
    q = quat_for_top(int(top), 0.0, front=int(side))          # side at heading -90 deg
    return quat_mul(quat_axis_angle((0, 0, 1), math.radians(heading_deg + 90.0)), q)


def face_toward(quat, heading_deg):
    """the number on the face of a die (orientation quat) whose outward normal is closest to world heading
    `heading_deg` in the horizontal plane (the truth for a side-face read)."""
    from ..scene.faces import FACE_NORMALS, quat_rotate
    d = (math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg)), 0.0)
    return max(FACE_NORMALS, key=lambda f: float(sum(a * b for a, b in zip(quat_rotate(quat, FACE_NORMALS[f]), d))))


ROT_SENTENCES = {
    "en": ["Turn {t} a quarter turn {r}.", "Rotate {t} by 90 degrees {r}.", "Give {t} a quarter turn {r}, keeping the "
           "same face on top."],
    "zh": ["把{t}{r}轉 90 度。", "將{t}{r}轉四分之一圈。", "把{t}{r}轉一下，頂面不變，轉 90 度。"],
}
ROT_WORDS = {"en": {-1: "clockwise", 1: "counter-clockwise"}, "zh": {-1: "順時針", 1: "逆時針"}}


def last_json(text: str, key: str):
    """the last JSON object in the text that has `key` (as scripts/validation/plan_decompose_score.py)."""
    dec = json.JSONDecoder()
    t = text.replace("```json", "").replace("```", "")
    for i in range(len(t) - 1, -1, -1):
        if t[i] != "{":
            continue
        try:
            o, _ = dec.raw_decode(t[i:])
        except ValueError:
            continue
        if isinstance(o, dict) and key in o:
            return o
    return None


def norm_colour(c):
    if c is None:
        return None
    c = str(c).strip().lower()
    if c in ("", "null", "none"):
        return None
    return c if c in COLOURS else COLOUR_WORDS.get(c, c)


def parse_read(text: str):
    """(colour, top) from a READ_DIE answer; None for what cannot be read."""
    o = last_json(text, "top") or last_json(text, "color") or {}
    c = norm_colour(o.get("color", o.get("colour")))
    try:
        t = int(o.get("top"))
        # a die has no 9 or 7: an upside-down 6 is read as 9, the printed 1 (with its flag) as 7 (start-frame check,
        # 2026-11-22: 16 and 4 of the 26 misreads of 250; round 3 used the same 9 -> 6 rule)
        t = {9: 6, 7: 1}.get(t, t)
        t = t if 1 <= t <= 6 else None
    except (TypeError, ValueError):
        t = None
    return (c if c in COLOURS else None), t


def resolve_die(table, spec):
    """index of the die that DIE names in the table, or raises ValueError. A qualifier picks between two dice of
    one colour (left = +y, back = +x), as dicepilot.skill_commands words it."""
    if not isinstance(spec, dict):
        raise ValueError("die is not an object")
    c = norm_colour(spec.get("colour"))
    top = spec.get("top")
    top = None if top in (None, "", "null") else int(top)
    pos = spec.get("position")
    pos = None if pos in (None, "", "null") else str(pos).lower()
    cand = [i for i, d in enumerate(table) if (c is None or d["colour"] == c) and (top is None or d["top"] == top)]
    if not cand:
        raise ValueError(f"no die matches {spec}")
    if len(cand) == 1:
        return cand[0]
    if pos in ("left", "right", "front", "back"):
        key = {"left": lambda i: table[i]["y"], "right": lambda i: -table[i]["y"], "back": lambda i: table[i]["x"],
               "front": lambda i: -table[i]["x"]}[pos]
        return max(cand, key=key)
    raise ValueError(f"{len(cand)} dice match {spec}")


def goal_from_answer(table, text: str, colour_fallback: bool = False):
    """(goal, error): the goal dict on the table, or None and why. colour_fallback: a die that the colour alone
    singles out is taken when colour + number (+ position) match no die (the number may be misread)."""
    o = last_json(text, "goal")
    if o is None:
        return None, "format: no JSON with a goal"
    g = o.get("goal")
    if not isinstance(g, dict):
        return None, "format: goal is not an object"
    try:
        k = resolve_die(table, o.get("die"))
    except (ValueError, TypeError) as e:
        spec = o.get("die") if isinstance(o.get("die"), dict) else {}
        c = norm_colour(spec.get("colour"))
        same = [i for i, d in enumerate(table) if c is not None and d["colour"] == c]
        if not (colour_fallback and len(same) == 1):
            return None, f"die: {e}"
        k = same[0]
    if g.get("zone"):
        return {"die": k, "kind": "zone"}, None
    if g.get("top") is not None:
        try:
            f = int(g["top"])
        except (TypeError, ValueError):
            return None, "format: top is not a number"
        if not 1 <= f <= 6:
            return None, f"format: top {f}"
        return {"die": k, "kind": "top", "face": f}, None
    if g.get("turn") is not None:
        d = str(g["turn"]).lower().replace("-", "").replace(" ", "").replace("_", "")
        if d not in ("clockwise", "counterclockwise", "anticlockwise"):
            return None, f"format: turn {g['turn']}"
        return {"die": k, "kind": "turn", "turn_deg": -90.0 if d == "clockwise" else 90.0}, None
    return None, f"format: unknown goal {g}"


def canonical(task: dict) -> str:
    """the plain English sentence of a task (the simulated user's restatement when the loop asks back)."""
    from dicepilot.prompts import CANON_TARGET, InstructionSampler
    t = CANON_TARGET[task["refer_by"]].format(c=task["colour"], n=task["start_top"])
    if task.get("turn_deg") is not None:
        return f"Turn {t} a quarter turn {'counter-clockwise' if task['turn_deg'] > 0 else 'clockwise'}."
    return InstructionSampler().bank["canonical"][str(task["level"])].format(t=t, g=task.get("goal_face"),
                                                                             f=task.get("goal_front"))


def goal_of_task(task: dict, die: int):
    """the true goal of a frozen loop task (dicepilot.tasks.Task as a dict) on table index `die`."""
    if task.get("turn_deg") is not None:
        return {"die": die, "kind": "turn", "turn_deg": float(task["turn_deg"])}
    if task["level"] == 1:
        return {"die": die, "kind": "zone"}
    return {"die": die, "kind": "top", "face": int(task["goal_face"])}


def same_goal(a, b) -> bool:
    if a is None or b is None or a["kind"] != b["kind"] or a["die"] != b["die"]:
        return False
    return a.get("face") == b.get("face") and a.get("turn_deg") == b.get("turn_deg")


def match_truth(table, P_xy, tol=0.025):
    """table index -> true die index (nearest true centre within tol, one-to-one), for scoring only."""
    out, used = {}, set()
    pairs = sorted((math.hypot(d["x"] - p[0], d["y"] - p[1]), i, k) for i, d in enumerate(table)
                   for k, p in enumerate(P_xy))
    for dist, i, k in pairs:
        if dist <= tol and i not in out and k not in used:
            out[i] = k
            used.add(k)
    return out


def follow(table, colour, near_xy, max_dist=0.08):
    """the index of the die of this colour nearest to near_xy (where the last op should have left it), or None."""
    cand = [(math.hypot(d["x"] - near_xy[0], d["y"] - near_xy[1]), i) for i, d in enumerate(table)
            if d["colour"] == colour]
    if not cand:
        return None
    dist, i = min(cand)
    return i if dist <= max_dist else None


def met(goal, die, zone, ops_done: int):
    """the loop's own verdict from the perceived die (None = not seen)."""
    if die is None:
        return False
    if goal["kind"] == "zone":
        cx, cy, half = zone
        return abs(die["x"] - cx) <= half and abs(die["y"] - cy) <= half
    if goal["kind"] == "top":
        return die["top"] == goal["face"]
    return ops_done >= 1                      # a quarter turn cannot be seen with yaw mod 90: done after one op
