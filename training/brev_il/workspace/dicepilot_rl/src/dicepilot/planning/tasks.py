"""Questions, reference goals, answer interpretation and scoring for the decomposition study.

Dice are numbered 1..5 in gt.json order. Three families per scene (seeded per scene and family):
  set_top  a set of dice (the blue ones / those now showing an odd or even number / all / all except one colour)
           must end with number g on top
  align    Level 3: a reference die; the other dice (or the blue ones, or one named die) must end with the reference's
           top and front faces
  sum      flip die T so that its top plus the top of die O equals N (O does not move)
Each question needs at least one skill call. A die is named by colour, and by left / right / front / back relative to
the other die of its colour (the axis on which the two are farther apart), as in dicepilot.skill_commands.
"""
from __future__ import annotations

import zlib

import numpy as np

from .dice_logic import flip, from_list, meets, plan_die, rotate

COLOURS_ZH = {"red": "紅色", "yellow": "黃色", "green": "綠色", "blue": "藍色", "natural": "原木色"}
QUAL_ZH = {"left": "左邊的", "right": "右邊的", "front": "前面的", "back": "後面的"}
TEMPLATES = {
    "set_top": {
        "en": ["Turn {S} so that {g} is on top.", "Make {S} show {g} on top.", "I want {S} to have {g} facing up."],
        "zh": ["把{S}都翻成 {g} 朝上。", "讓{S}的頂面都是 {g}。", "我要{S}都是數字 {g} 朝上。"],
    },
    "align": {
        "en": ["Use {R} as the reference and turn {S} so that the top and front faces match it.",
               "Make {S} sit exactly like {R}: the same number on top and the same number facing the robot.",
               "Align {S} with {R}, top face and front face."],
        "zh": ["以{R}為基準，把{S}轉成頂面和正面都跟它一樣。", "讓{S}的擺法和{R}完全相同：頂面數字一樣，朝向機器人的那面也一樣。",
               "把{S}對齊{R}，頂面和正面都要相同。"],
    },
    "sum": {
        "en": ["Flip {T} so that its top number and the top number of {O} add up to {N}.",
               "Make the top numbers of {T} and {O} add up to {N} by moving only {T}.",
               "Leave {O} where it is and flip {T} until the two top numbers total {N}."],
        "zh": ["翻轉{T}，讓它和{O}的頂面數字加起來是 {N}。", "只動{T}，讓{T}和{O}頂面的數字總和等於 {N}。",
               "{O}不要動，把{T}翻到兩顆頂面加起來是 {N}。"],
    },
}
SET_EN = {"colour": "all the {c} dice", "parity": "every die that now shows an {p} number", "all": "all the dice",
          "except": "all the dice except the {c} one"}
SET_ZH = {"colour": "所有{c}骰子", "parity": "現在頂面是{p}的每一顆骰子", "all": "所有骰子", "except": "除了{c}以外的所有骰子"}
PARITY_ZH = {"odd": "奇數", "even": "偶數"}
FAMILIES = ("set_top", "align", "sum")


# ------------------------------------------------------------------------------------------------ scene
def scene_from_gt(g):
    """[{"id", "colour", "x_mm", "y_mm", "faces", "numbering"}] from a gt.json dict. gt.json files rendered before
    scene v2 carry no numbering; their dice are "ccw"."""
    return [{"id": i + 1, "colour": d["colour"], "x_mm": round(d["pos"][0] * 1e3, 1), "y_mm": round(d["pos"][1] * 1e3, 1),
             "faces": from_list(d["slot_faces"]), "numbering": d.get("numbering", "ccw")}
            for i, d in enumerate(g["dice"])]


def qualifier(dice, k):
    """None if die k's colour is unique, else left / right / front / back relative to the other die of its colour."""
    me = dice[k - 1]
    same = [d for d in dice if d["colour"] == me["colour"] and d["id"] != k]
    if not same:
        return None
    o = same[0]
    dx, dy = me["x_mm"] - o["x_mm"], me["y_mm"] - o["y_mm"]
    if abs(dy) >= abs(dx):
        return "left" if dy > 0 else "right"
    return "back" if dx > 0 else "front"


def name(dice, k, lang):
    c, q = dice[k - 1]["colour"], qualifier(dice, k)
    if lang == "en":
        return f"the {q + ' ' if q else ''}{c} die"
    return f"{QUAL_ZH[q] if q else ''}{COLOURS_ZH[c]}骰子"


def resolve_die(dice, spec):
    """die id for {"colour", "position"}; None when it does not single out one die."""
    if not isinstance(spec, dict):
        return None
    c, p = spec.get("colour"), spec.get("position")
    cand = [d for d in dice if d["colour"] == c]
    if len(cand) == 1 and p in (None, "", "null"):
        return cand[0]["id"]
    if len(cand) == 2 and p in ("left", "right", "front", "back"):
        key = {"left": lambda d: d["y_mm"], "right": lambda d: -d["y_mm"], "back": lambda d: d["x_mm"],
               "front": lambda d: -d["x_mm"]}[p]
        return max(cand, key=key)["id"]
    if len(cand) == 1 and p in ("left", "right", "front", "back"):
        return cand[0]["id"]          # a needless qualifier on a unique colour still names the die
    return None


# ------------------------------------------------------------------------------------------------ questions
def _needs_work(dice, goals):
    return any(plan_die(dice[k - 1]["faces"], g) for k, g in goals.items())


def make_question(dice, scene_id, family, tries=200):
    """{"family", "params", "goals": {id: {"top", "front"}}, "set": [...], "text": {"en", "zh"}, "template": i}"""
    rng = np.random.default_rng(zlib.crc32(f"{scene_id}/{family}".encode()))
    ids = [d["id"] for d in dice]
    for _ in range(tries):
        tpl = int(rng.integers(3))
        if family == "set_top":
            kind = str(rng.choice(["colour", "parity", "all", "except"]))
            p = c = None
            if kind == "colour":
                c = "blue"
                sel = [d["id"] for d in dice if d["colour"] == c]
            elif kind == "parity":
                p = str(rng.choice(["odd", "even"]))
                sel = [d["id"] for d in dice if (d["faces"]["top"] % 2 == 1) == (p == "odd")]
                if len(sel) < 2:
                    continue
            elif kind == "all":
                sel = ids
            else:
                c = str(rng.choice(["red", "yellow", "green"]))
                sel = [d["id"] for d in dice if d["colour"] != c]
            g = int(rng.integers(1, 7))
            goals = {k: {"top": g, "front": None} for k in sel}
            if not _needs_work(dice, goals):
                continue
            S_en = SET_EN[kind].format(c=c, p=p)
            S_zh = SET_ZH[kind].format(c=COLOURS_ZH.get(c, ""), p=PARITY_ZH.get(p, ""))
            text = {"en": TEMPLATES[family]["en"][tpl].format(S=S_en, g=g),
                    "zh": TEMPLATES[family]["zh"][tpl].format(S=S_zh, g=g)}
            params = {"selector": kind, "colour": c, "parity": p, "g": g}
        elif family == "align":
            r = int(rng.choice(ids))
            ref = dice[r - 1]
            kind = str(rng.choice(["others", "group_or_one"]))
            if kind == "others":
                sel = [k for k in ids if k != r]
                S_en, S_zh = "the other dice", "其他骰子"
            elif ref["colour"] != "blue" and rng.random() < 0.5:
                kind = "blue"
                sel = [d["id"] for d in dice if d["colour"] == "blue"]
                S_en, S_zh = "the blue dice", "藍色骰子"
            else:
                kind = "one"
                others = [d for d in dice if d["id"] != r and qualifier(dice, d["id"]) is None]
                o = others[int(rng.integers(len(others)))]
                sel = [o["id"]]
                S_en, S_zh = name(dice, o["id"], "en"), name(dice, o["id"], "zh")
            goals = {k: {"top": ref["faces"]["top"], "front": ref["faces"]["front"]} for k in sel}
            if not _needs_work(dice, goals):
                continue
            text = {"en": TEMPLATES[family]["en"][tpl].format(R=name(dice, r, "en"), S=S_en),
                    "zh": TEMPLATES[family]["zh"][tpl].format(R=name(dice, r, "zh"), S=S_zh)}
            params = {"reference": r, "scope": kind}
        else:
            t, o = (int(v) for v in rng.choice(ids, 2, replace=False))
            ot = dice[o - 1]["faces"]["top"]
            Ns = [n for n in range(5, 11) if 1 <= n - ot <= 6 and n - ot != dice[t - 1]["faces"]["top"]]
            if not Ns:
                continue
            N = int(rng.choice(Ns))
            sel = [t]
            goals = {t: {"top": N - ot, "front": None}}
            text = {"en": TEMPLATES[family]["en"][tpl].format(T=name(dice, t, "en"), O=name(dice, o, "en"), N=N),
                    "zh": TEMPLATES[family]["zh"][tpl].format(T=name(dice, t, "zh"), O=name(dice, o, "zh"), N=N)}
            params = {"target": t, "other": o, "N": N}
        return {"family": family, "params": params, "set": sorted(sel), "goals": {str(k): v for k, v in goals.items()},
                "text": text, "template": tpl,
                "min_calls": sum(len(plan_die(dice[k - 1]["faces"], g)) for k, g in goals.items())}
    raise RuntimeError(f"no question for {scene_id}/{family}")


# ------------------------------------------------------------------------------------------------ answers -> steps
def steps_from_goals(dice, goals):
    """[(die, action)] from per-die goals {id: {"top", "front"}} with the BFS planner; raises ValueError if a goal is
    unreachable or a die id unknown."""
    out = []
    for k, g in goals.items():
        k = int(k)
        if not 1 <= k <= len(dice):
            raise ValueError(f"unknown die {k}")
        path = plan_die(dice[k - 1]["faces"], g)
        if path is None:
            raise ValueError(f"unreachable goal {g} for die {k}")
        out += [(k, a) for a in path]
    return out


def goals_from_dsl(dice, obj):
    """per-die goals from the goal language of variant 3; raises ValueError when it cannot be resolved."""
    sel, goal = obj.get("dice"), obj.get("goal")
    if not isinstance(sel, dict) or not isinstance(goal, dict):
        raise ValueError("missing dice / goal")
    ref = None
    if "match" in goal:
        ref = resolve_die(dice, goal["match"])
        if ref is None:
            raise ValueError("reference die not resolved")
    if sel.get("all"):
        ids = [d["id"] for d in dice]
    elif sel.get("others"):
        if ref is None:
            raise ValueError("'others' without a match reference")
        ids = [d["id"] for d in dice if d["id"] != ref]
    elif sel.get("colour"):
        ids = [d["id"] for d in dice if d["colour"] == sel["colour"]]
    elif sel.get("except_colour"):
        ids = [d["id"] for d in dice if d["colour"] != sel["except_colour"]]
    elif sel.get("top_parity") in ("odd", "even"):
        ids = [d["id"] for d in dice if (d["faces"]["top"] % 2 == 1) == (sel["top_parity"] == "odd")]
    elif sel.get("die") is not None:
        k = resolve_die(dice, sel["die"])
        if k is None:
            raise ValueError("die not resolved")
        ids = [k]
    else:
        raise ValueError(f"unknown selector {sel}")
    if not ids:
        raise ValueError("empty selection")
    if "top" in goal:
        return {k: {"top": int(goal["top"]), "front": None} for k in ids}
    if ref is not None:
        f = dice[ref - 1]["faces"]
        return {k: {"top": f["top"], "front": f["front"]} for k in ids}
    if "sum_with" in goal:
        o = resolve_die(dice, goal["sum_with"])
        if o is None:
            raise ValueError("sum partner not resolved")
        if len(ids) != 1:
            raise ValueError("sum goal needs one die")
        return {ids[0]: {"top": int(goal["total"]) - dice[o - 1]["faces"]["top"], "front": None}}
    raise ValueError(f"unknown goal {goal}")


def steps_from_list(steps):
    """[(die, action)] from variant 1's {"steps": [...]}; raises ValueError on a malformed step."""
    out = []
    for s in steps:
        sk = str(s.get("skill", "")).lower()
        if sk == "flip":
            out.append((int(s["die"]), ("flip", int(s["face"]))))
        elif sk == "rotate":
            d = str(s.get("direction", "")).lower().replace("-", "").replace(" ", "")
            if d not in ("clockwise", "counterclockwise"):
                raise ValueError(f"bad direction {d}")
            out.append((int(s["die"]), ("rotate", d)))
        else:
            raise ValueError(f"unknown skill {sk}")
    return out


# ------------------------------------------------------------------------------------------------ scoring
def execute(dice, steps):
    """final faces per die and the touched dice; raises ValueError on an invalid step (unknown die, flipping the top /
    bottom or a number the die does not have)."""
    faces = {d["id"]: dict(d["faces"]) for d in dice}
    touched = set()
    for k, (kind, arg) in steps:
        if k not in faces:
            raise ValueError(f"unknown die {k}")
        faces[k] = flip(faces[k], arg) if kind == "flip" else rotate(faces[k], arg)
        touched.add(k)
    return faces, touched


def score(dice, q, steps):
    """{"success", "category", "n_calls"}; steps = [(die, action)] or an exception message (str)."""
    if isinstance(steps, str):
        kind = steps.split(":")[0]
        return {"success": False, "category": kind if kind in ("invalid", "truncated") else "format", "detail": steps,
                "n_calls": None}
    try:
        faces, touched = execute(dice, steps)
    except (ValueError, KeyError) as e:
        return {"success": False, "category": "invalid", "detail": str(e), "n_calls": len(steps)}
    goals = {int(k): v for k, v in q["goals"].items()}
    outside = sorted(k for k in touched if k not in goals and faces[k] != dice[k - 1]["faces"])
    missed = sorted(k for k, g in goals.items() if not meets(faces[k], g) and k not in touched)
    wrong = sorted(k for k, g in goals.items() if not meets(faces[k], g) and k in touched)
    cat = "success"
    if outside:
        cat = "touched_other"
    elif missed:
        cat = "missed_die"
    elif wrong:
        cat = "wrong_state"
    return {"success": cat == "success", "category": cat, "outside": outside, "missed": missed, "wrong": wrong,
            "n_calls": len(steps)}
