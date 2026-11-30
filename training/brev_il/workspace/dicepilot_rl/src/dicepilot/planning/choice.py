"""Candidate op sequences for one die and one goal, scored by the feasibility head, and the three ways to pick one
(docs/Learned_Decisions_Plan_v0.1.md sections 5-6). Shared by the offline comparison (scripts/eval/choice_offline.py)
and the whole loop with --heads (scripts/eval/run_loop.py). No IK here: the pose after an op comes from the face table
geometry (dicepilot.expert.heads.Heads.after_op), the scores from H1.

  A  code      among goal-reaching candidates with score >= 0.5: fewest ops, then the highest score (None = no plan)
  B  VLM       reads the list with the scores; the option letter with the highest probability
  C  SayCan    reads the list without the scores; option probability x score, argmax
"""
from __future__ import annotations

import zlib

import numpy as np

from ..scene.faces import slot_faces
from . import dice_logic as DL

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SIDES = ("front", "back", "left", "right")


def state(q):
    return DL.from_list(slot_faces(q))


def meets(s, goal):
    return s["top"] == goal["top"] and (goal.get("front") is None or s["front"] == goal["front"])


def ops_of(q):
    s = state(q)
    return [("TR", int(s[sl])) for sl in SIDES] + [("PP", 90.0), ("PP", -90.0)]


def op_text(op):
    return f"flip {op[1]}" if op[0] == "TR" else ("turn counterclockwise" if float(op[1]) > 0 else "turn clockwise")


def chain(h, P, Q, k, ops):
    """poses before each op and after the last: list of (P, Q)"""
    out = [(P, Q)]
    for op in ops:
        out.append(h.after_op(out[-1][0], out[-1][1], k, tuple(op)))
    return out


def enumerate_candidates(h, P, Q, k, goal, max_cands=12, max_len=4):
    """(L*, candidates): goal-reaching sequences of length L* and L*+1 (<= max_len; the first max_cands in enumeration
    order) + the single ops that do not reach the goal. Each candidate {"ops", "reaches"}."""
    level, found, L = [((), P, Q)], {}, None
    for depth in range(1, max_len + 1):
        nxt = []
        for ops, Pc, Qc in level:
            for op in ops_of(Qc[k]):
                P2, Q2 = h.after_op(Pc, Qc, k, op)
                nxt.append((ops + (op,), P2, Q2))
        level = nxt
        hits = [o for o, _, Q2 in level if meets(state(Q2[k]), goal)]
        if hits:
            found[depth] = hits
            if L is None:
                L = depth
            if depth == L + 1:
                break
    if L is None:
        return None, []
    reach = (found.get(L, []) + found.get(L + 1, []))[:max_cands]
    single = [(op,) for op in ops_of(Q[k])]
    distract = [s for s in single if s not in reach]
    return L, [{"ops": [list(o) for o in s], "reaches": True} for s in reach] + \
        [{"ops": [list(o) for o in s], "reaches": False} for s in distract]


def score_candidates(h, P, Q, k, cands, key):
    """adds p_ops (H1 per op along the predicted chain), score (product), shown (top / front after each op); shuffles
    the order (seeded by key) and assigns option letters."""
    for c in cands:
        ch = chain(h, P, Q, k, c["ops"])
        c["p_ops"] = [round(h.p_op(ch[i][0], ch[i][1], k, tuple(op)), 4) for i, op in enumerate(c["ops"])]
        c["score"] = round(float(np.prod(c["p_ops"])), 4)
        c["shown"] = [{"top": state(Qc[k])["top"], "front": state(Qc[k])["front"]} for _, Qc in ch[1:]]
    order = np.random.default_rng(zlib.crc32((key + "/order").encode())).permutation(len(cands))
    cands = [cands[i] for i in order]
    for i, c in enumerate(cands):
        c["label"] = LETTERS[i]
    return cands


HEAD = ("A robot arm must reorient one die on a table.\n"
        "Die now: top {top}, front {front} (front = the face towards the robot), back {back}, left {left}, "
        "right {right}, bottom {bottom}.\n"
        "Goal: {goal}.\n"
        "Actions: \"flip N\" tips the die so that face N (now a side face) ends on top; \"turn counterclockwise\" / "
        "\"turn clockwise\" rotates the die a quarter turn as seen from above.\n")
B_TAIL = ("Candidate action sequences. For each: the die's top and front after every action, and \"doable\" = the "
          "estimated probability that the robot can carry out every action of the sequence (from learned feasibility "
          "models).\n{options}\n"
          "Choose the sequence the robot should execute. It must reach the goal; an action that is not doable fails.\n"
          "Answer with the letter only.")
C_TAIL = ("Candidate action sequences, with the die's top and front after every action:\n{options}\n"
          "Which sequence reaches the goal? Answer with the letter only.")


def goal_text(g):
    return f"{g['top']} on top" + (f" and {g['front']} at the front" if g.get("front") is not None else "")


def option_line(c, scores):
    steps = "; ".join(f"{op_text(op)} -> top {s['top']}, front {s['front']}" for op, s in zip(c["ops"], c["shown"]))
    return f"{c['label']}) {steps}" + (f" | doable {c['score']:.2f}" if scores else "")


def prompts(now, goal, cands):
    """(prompt B with the scores, prompt C without)"""
    head = HEAD.format(goal=goal_text(goal), **now)
    b = head + B_TAIL.format(options="\n".join(option_line(c, True) for c in cands))
    c = head + C_TAIL.format(options="\n".join(option_line(c, False) for c in cands))
    return b, c


def probs_from_logits(logits, n):
    lg = np.asarray(logits, np.float64)[:n]
    p = np.exp(lg - lg.max())
    return p / p.sum()


def choose(cands, arm, probs=None):
    """index of the chosen candidate (None: arm A found no goal-reaching candidate with score >= 0.5)."""
    if arm == "A":
        ok = [i for i, c in enumerate(cands) if c["reaches"] and c["score"] >= 0.5]
        return min(ok, key=lambda i: (len(cands[i]["ops"]), -cands[i]["score"])) if ok else None
    if arm == "B":
        return int(np.argmax(probs))
    return int(np.argmax(np.asarray(probs) * np.array([c["score"] for c in cands])))
