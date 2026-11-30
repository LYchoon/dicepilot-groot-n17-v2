"""Evaluation of the D2 smoke predictions against the render GT (see scripts/validation/dice_vlm_smoke.py).

Inventory matching (per image): predicted boxes vs GT dice that are visible in the view (required + optional, see
dicepilot.perception.gt). A pair is admissible when the predicted box centre lies inside the GT visible box grown by 25 % per side
or IoU >= 0.3; Hungarian assignment on centre distance / GT box size. Matched required dice are true positives;
matches to optional dice are ignored (neither TP nor FP); unmatched predictions are false positives; unmatched
required dice are misses. Field accuracy is computed on matched required dice: colour; top number where the top face
is readable; front (camera-facing side) number where that face is readable. centre-hit = predicted box centre inside
the GT visible box; IoU >= 0.5 against the GT visible box. "Scene perfect" = no miss, no false positive, every matched
die's colour right and (where readable) its top number right.
"""
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import parse as P
from .gt import view_dice

COLOURS = ("red", "yellow", "green", "blue")


def fix96(v):
    """a d6 has no 9: an upside-down underlined 6 read as 9 is a 6."""
    return 6 if v == 9 else v


def iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def inside(p, b, grow=0.0):
    gw, gh = (b[2] - b[0]) * grow, (b[3] - b[1]) * grow
    return b[0] - gw <= p[0] <= b[2] + gw and b[1] - gh <= p[1] <= b[3] + gh


def load_predictions(out):
    recs = {}
    for fn in sorted(glob.glob(os.path.join(out, "predictions*.jsonl"))):
        for line in open(fn):
            try:
                r = json.loads(line)
            except Exception:
                continue
            recs[r["key"]] = r
    return list(recs.values())


def match_inventory(pred, gdice):
    vis = [g for g in gdice if g["cls"] != "absent"]
    P = [p for p in pred if p.get("box") is not None]
    nobox = len(pred) - len(P)
    cost = np.full((len(P), len(vis)), 1e6)
    for i, p in enumerate(P):
        pc = centre(p["box"])
        for j, g in enumerate(vis):
            b = g["bbox"]
            if inside(pc, b, 0.25) or iou(p["box"], b) >= 0.3:
                gc = centre(b)
                cost[i, j] = np.hypot(pc[0] - gc[0], pc[1] - gc[1]) / max(b[2] - b[0], b[3] - b[1], 1.0)
    pairs = []
    if len(P) and len(vis):
        r, c = linear_sum_assignment(cost)
        pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] < 1e5]
    mp = {i for i, _ in pairs}
    mg = {j for _, j in pairs}
    rows = []
    for i, j in pairs:
        p, g = P[i], vis[j]
        if g["cls"] != "required":
            continue
        rows.append({"gid": g["id"], "color_gt": g["color"], "color_pred": p["color"], "top_gt": g["top"], "top_pred": p["top"],
                     "top_ok": g["top_ok"], "front_gt": g["cam_face"], "front_pred": p["front"], "front_ok": g["front_ok"],
                     "iou": round(iou(p["box"], g["bbox"]), 3), "chit": inside(centre(p["box"]), g["bbox"]),
                     "top_angle": g["top_angle"], "front_angle": g["cam_face_angle"], "size_px": g["size_px"],
                     "is_under": g["is_under"], "stacked": g["stacked_on"] is not None, "touching": g["touching"] is not None or
                     any(o["touching"] == g["id"] for o in gdice), "box": p["box"], "gt_box": g["bbox"]})
    misses = [g for j, g in enumerate(vis) if g["cls"] == "required" and j not in mg]
    fps = [P[i] for i in range(len(P)) if i not in mp]
    n_req = sum(g["cls"] == "required" for g in vis)
    return rows, misses, fps, nobox, n_req


def eval_inventory(rec, gt):
    view = rec["views"][0]
    gd = view_dice(gt, view)
    rows, misses, fps, nobox, n_req = match_inventory(rec["parsed"]["dice"], gd)
    ccount = Counter(d["color"] for d in gt["dice"])
    for r in rows:
        d = gt["dice"][r["gid"]]
        r["dup"] = ccount[d["color"]] >= 2
        r["bottom"] = 7 - d["top"]
    n_tp = len(rows)
    col_ok = sum(r["color_pred"] == r["color_gt"] for r in rows)
    top_rows = [r for r in rows if r["top_ok"]]
    top_ok = sum(r["top_pred"] == r["top_gt"] for r in top_rows)
    top_ok96 = sum(fix96(r["top_pred"]) == r["top_gt"] for r in top_rows)
    fr_rows = [r for r in rows if r["front_ok"]]
    fr_ok = sum(r["front_pred"] == r["front_gt"] for r in fr_rows)
    fr_ans = sum(r["front_pred"] is not None for r in fr_rows)
    perfect = (not misses and not fps and nobox == 0 and col_ok == n_tp and top_ok == len(top_rows))
    perfect96 = (not misses and not fps and nobox == 0 and col_ok == n_tp and top_ok96 == len(top_rows))
    # counts derived from the inventory (all listed dice, boxed or not)
    pc = Counter(p["color"] for p in rec["parsed"]["dice"])
    cnt = count_eval({c: pc.get(c, 0) for c in COLOURS}, gt, view)
    if rec["task"] == "multi":  # front number read from image 2 (front view): re-score front against the front view GT
        fv = {g["id"]: g for g in view_dice(gt, rec["views"][1])}
        for r in rows:
            g = fv[r["gid"]]
            r["front_gt"], r["front_ok"] = g["cam_face"], g["front_ok"]
        fr_rows = [r for r in rows if r["front_ok"]]
        fr_ok = sum(r["front_pred"] == r["front_gt"] for r in fr_rows)
        fr_ans = sum(r["front_pred"] is not None for r in fr_rows)
    return {"n_req": n_req, "n_tp": n_tp, "n_fn": len(misses), "n_fp": len(fps) + nobox, "col_ok": col_ok,
            "top_n": len(top_rows), "top_ok": top_ok, "top_ok96": top_ok96, "perfect96": int(perfect96), "front_n": len(fr_rows), "front_ok": fr_ok, "front_answered": fr_ans,
            "iou50": sum(r["iou"] >= 0.5 for r in rows), "chit": sum(r["chit"] for r in rows), "perfect": int(perfect),
            "json_ok": int(rec["parsed"].get("json_ok", True)), "count_exact_vis": cnt["vis_ok"], "count_exact_true": cnt["true_ok"],
            "rows": rows, "misses": [{"id": g["id"], "color": g["color"], "top": g["top"], "bbox": g["bbox"], "vis_frac": g["vis_frac"]} for g in misses],
            "fps": [{"color": p["color"], "top": p["top"], "box": p.get("box")} for p in fps]}


def count_eval(pred_counts, gt, view):
    gd = view_dice(gt, view)
    true = Counter(d["color"] for d in gt["dice"])
    req = Counter(g["color"] for g in gd if g["cls"] == "required")
    opt = Counter(g["color"] for g in gd if g["cls"] == "optional")
    if pred_counts is None:
        return {"vis_ok": 0, "true_ok": 0, "abs_err": None}
    pc = {c: (pred_counts.get(c) or 0) for c in COLOURS}
    vis_ok = all(req[c] <= pc[c] <= req[c] + opt[c] for c in COLOURS)
    true_ok = all(pc[c] == true[c] for c in COLOURS)
    return {"vis_ok": int(vis_ok), "true_ok": int(true_ok), "abs_err": int(sum(abs(pc[c] - true[c]) for c in COLOURS))}


def eval_query(rec, gt):
    view = rec["views"][0]
    q = rec["q"]
    gd = view_dice(gt, view)
    box = rec["parsed"]["box"]
    out = {"qid": q["qid"], "kind": q["kind"], "n_boxes": rec["parsed"].get("n_boxes", 1)}
    if box is None:
        out["outcome"] = "correct_null" if q["target"] is None else "null"
        return out
    pc = centre(box)
    hit = [g for g in gd if g["cls"] != "absent" and inside(pc, g["bbox"])]
    if q["target"] is None:
        out["outcome"] = "false_box"
        out["hit_colour"] = hit[0]["color"] if hit else None
        out["same_colour"] = bool(hit) and hit[0]["color"] == q["colour"]
        return out
    tgt = next(g for g in gd if g["id"] == q["target"])
    if inside(pc, tgt["bbox"]):
        out["outcome"] = "hit"
        out["iou"] = round(iou(box, tgt["bbox"]), 3)
    elif hit:
        out["outcome"] = "wrong_die"
        out["same_colour"] = hit[0]["color"] == q["colour"]
    else:
        out["outcome"] = "miss"
    return out


def group_key(rec, gt):
    v = rec["views"][0]
    return {"task": rec["task"] + (f":{rec['set']}" if rec.get("set") else ""), "view": "+".join(rec["views"]) if rec["task"] == "multi" else v,
            "cam": v.split("_")[0], "res": "480" if v.endswith("_480") else "720", "look": gt["look"], "light": gt["light"], "kind": gt["kind"]}


def agg_inventory(items):
    s = defaultdict(int)
    for it in items:
        for k in ("n_req", "n_tp", "n_fn", "n_fp", "col_ok", "top_n", "top_ok", "top_ok96", "front_n", "front_ok", "front_answered",
                  "iou50", "chit", "perfect", "perfect96", "json_ok", "count_exact_vis", "count_exact_true"):
            s[k] += it[k]
    n = len(items)
    f = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {"images": n, "dice_required": s["n_req"], "recall": f(s["n_tp"], s["n_req"]), "precision": f(s["n_tp"], s["n_tp"] + s["n_fp"]),
            "false_pos_per_image": f(s["n_fp"], n), "colour_acc": f(s["col_ok"], s["n_tp"]), "top_acc": f(s["top_ok"], s["top_n"]),
            "top_n": s["top_n"], "top_acc_96rule": f(s["top_ok96"], s["top_n"]), "scene_perfect_96rule": f(s["perfect96"], n),
            "front_acc": f(s["front_ok"], s["front_n"]), "front_answered": f(s["front_answered"], s["front_n"]),
            "front_n": s["front_n"], "iou50": f(s["iou50"], s["n_tp"]), "centre_hit": f(s["chit"], s["n_tp"]),
            "scene_perfect": f(s["perfect"], n), "json_ok": f(s["json_ok"], n), "count_exact_vis": f(s["count_exact_vis"], n),
            "count_exact_true": f(s["count_exact_true"], n),
            "e2e_die_acc": f(sum(sum(r["color_pred"] == r["color_gt"] and (not r["top_ok"] or r["top_pred"] == r["top_gt"]) for r in it["rows"]) for it in items), s["n_req"])}


def latency_stats(recs):
    if not recs:
        return {}
    if any("t_sam" in r["timing"] for r in recs):  # two-stage records: SAM + crop reads
        tot = np.array([r["timing"]["t_total"] for r in recs], float)
        q = lambda a, p: round(float(np.percentile(a, p)), 3)  # noqa: E731
        return {"n": len(recs), "total_med_s": q(tot, 50), "total_p90_s": q(tot, 90),
                "sam_med_s": q(np.array([r["timing"]["t_sam"] for r in recs], float), 50),
                "vlm_med_s": q(np.array([r["timing"]["t_vlm"] for r in recs], float), 50),
                "crops_med": q(np.array([r["timing"]["n_crops"] for r in recs], float), 50)}
    T = lambda k: np.array([r["timing"][k] for r in recs], float)  # noqa: E731
    tot, first, dec, nin, nout = T("t_total"), T("t_first"), T("t_decode"), T("n_in"), T("n_out")
    rate = (nout - 1) / np.maximum(dec, 1e-6)
    q = lambda a, p: round(float(np.percentile(a, p)), 3)  # noqa: E731
    return {"n": len(recs), "total_med_s": q(tot, 50), "total_p90_s": q(tot, 90), "first_token_med_s": q(first, 50),
            "decode_med_s": q(dec, 50), "n_in_med": q(nin, 50), "n_out_med": q(nout, 50), "decode_tok_s_med": q(rate, 50),
            "pre_med_s": q(T("t_pre"), 50)}


def evaluate(data, out, write=True):
    recs = load_predictions(out)
    gts = {}
    for r in recs:  # re-parse from the raw text with the current parsers (two-stage records keep their own parse)
        if r["task"] == "two" or not isinstance(r.get("raw"), str):
            continue
        g0 = gts.setdefault(r["scene"], json.load(open(os.path.join(data, r["scene"], "gt.json"))))
        w, h = g0["views"][r["views"][0]]["res"]
        if r["task"] in ("inv", "inv_up2", "inv_p2", "multi"):
            r["parsed"] = P.parse_inventory(r["raw"], w, h)
        elif r["task"] == "inv_c":
            r["parsed"] = P.parse_compact(r["raw"], w, h)
        elif r["task"] == "count":
            r["parsed"] = P.parse_count(r["raw"])
        elif r["task"] == "query":
            r["parsed"] = P.parse_ground(r["raw"], w, h)

    def G(sc):
        if sc not in gts:
            gts[sc] = json.load(open(os.path.join(data, sc, "gt.json")))
        return gts[sc]

    inv_items, cnt_items, q_items = [], [], []
    for r in recs:
        gt = G(r["scene"])
        gk = group_key(r, gt)
        if r["task"] in ("inv", "inv_up2", "inv_p2", "inv_c", "multi", "two"):
            e = eval_inventory(r, gt)
            inv_items.append({**gk, **e, "key": r["key"], "scene": r["scene"]})
        elif r["task"] == "count":
            e = count_eval(r["parsed"]["counts"], gt, r["views"][0])
            cnt_items.append({**gk, **e, "key": r["key"]})
        elif r["task"] == "query":
            e = eval_query(r, gt)
            q_items.append({**gk, **e, "key": r["key"]})

    M = {"n_records": len(recs), "inventory": {}, "count": {}, "query": {}, "latency": {}}
    # inventory: by task x view (cam+res), then by look / light / kind for the 720p single view
    by = defaultdict(list)
    for it in inv_items:
        by[(it["task"], it["view"])].append(it)
        by[(it["task"], it["view"], it["look"])].append(it)
        if it["task"] == "inv" and it["res"] == "720":
            by[("inv", "all720")].append(it)
            for k in ("look", "light", "kind"):
                by[("inv", "all720", f"{k}={it[k]}")].append(it)
                by[("inv", it["view"], f"{k}={it[k]}")].append(it)
        if it["task"] == "inv" and it["res"] == "480":
            by[("inv", "all480")].append(it)
    M["inventory"] = {"|".join(k): agg_inventory(v) for k, v in sorted(by.items())}
    # paired 720 vs 480 (same scenes / cameras)
    s480 = {(it["scene"], it["cam"]) for it in inv_items if it["task"] == "inv" and it["res"] == "480"}
    paired = [it for it in inv_items if it["task"] == "inv" and it["res"] == "720" and (it["scene"], it["cam"]) in s480]
    if paired:
        M["inventory"]["inv|paired720_for_480"] = agg_inventory(paired)
    # count
    byc = defaultdict(list)
    for it in cnt_items:
        byc[it["view"]].append(it)
        byc[f"{it['view']}|{it['look']}"].append(it)
    M["count"] = {k: {"images": len(v), "exact_vis": round(np.mean([x["vis_ok"] for x in v]), 4),
                      "exact_true": round(np.mean([x["true_ok"] for x in v]), 4),
                      "abs_err_mean": round(float(np.mean([x["abs_err"] for x in v if x["abs_err"] is not None] or [np.nan])), 3)}
                  for k, v in sorted(byc.items())}
    # queries
    byq = defaultdict(list)
    for it in q_items:
        byq[f"{it['qid']}|{it['view']}"].append(it)
        byq[f"{it['qid']}|all"].append(it)
        byq[f"{it['qid']}|{it['look']}"].append(it)
    M["query"] = {k: {"n": len(v), **{o: round(c / len(v), 4) for o, c in Counter(x["outcome"] for x in v).items()},
                      "same_colour_wrong": sum(bool(x.get("same_colour")) for x in v)} for k, v in sorted(byq.items())}
    # latency per task family (and per worker tag)
    fam = defaultdict(list)
    for r in recs:
        name = r["task"] + (f":{r['set']}" if r.get("set") else "") + (":480" if r["views"][0].endswith("_480") else "")
        fam[f"{name}|{r.get('parallel_tag', '')}"].append(r)
    M["latency"] = {k: latency_stats(v) for k, v in sorted(fam.items())}
    gpus = [r["gpu"] for r in recs if r.get("gpu")]
    if gpus:
        M["gpu_snapshots"] = {"n": len(gpus), "gpu0_util_med": float(np.median([g[0][1] for g in gpus])),
                              "gpu0_mem_used_med_mib": float(np.median([g[0][2] for g in gpus]))}
    # confusion data (720p single-view inventory, matched required dice)
    conf_top = np.zeros((6, 8), int)  # gt 1..6 x pred 1..6, other, null
    conf_col = np.zeros((4, 5), int)
    conf_top_by_cam = defaultdict(lambda: np.zeros((6, 8), int))
    for it in inv_items:
        if it["task"] != "inv" or it["res"] != "720":
            continue
        for r in it["rows"]:
            ci = COLOURS.index(r["color_gt"])
            conf_col[ci, COLOURS.index(r["color_pred"]) if r["color_pred"] in COLOURS else 4] += 1
            if r["top_ok"]:
                tp = r["top_pred"]
                col = tp - 1 if isinstance(tp, int) and 1 <= tp <= 6 else 7 if tp is None else 6
                conf_top[r["top_gt"] - 1, col] += 1
                conf_top_by_cam[it["cam"]][r["top_gt"] - 1, col] += 1
    M["confusion"] = {"top": conf_top.tolist(), "top_cols": ["1", "2", "3", "4", "5", "6", "other", "null"],
                      "colour": conf_col.tolist(), "colour_cols": list(COLOURS) + ["other"],
                      "top_by_cam": {k: v.tolist() for k, v in conf_top_by_cam.items()}}
    # top-number accuracy vs numeral rotation in the image (single view 720p)
    ang = defaultdict(lambda: [0, 0])
    for it in inv_items:
        if it["task"] == "inv" and it["res"] == "720":
            for r in it["rows"]:
                if r["top_ok"]:
                    a = abs(((r["top_angle"] + 180) % 360) - 180)
                    b = "0-45" if a < 45 else "45-135" if a < 135 else "135-180"
                    ang[b][0] += r["top_pred"] == r["top_gt"]
                    ang[b][1] += 1
    M["top_acc_by_numeral_rotation"] = {k: {"acc": round(v[0] / v[1], 4), "n": v[1]} for k, v in sorted(ang.items())}
    # failure-mode breakdowns (single-view 720p inventory, matched required dice)
    fac = defaultdict(lambda: {"n": 0, "col": 0, "top_n": 0, "top": 0})
    other_top = Counter()
    top_err_kind = defaultdict(Counter)
    for it in inv_items:
        if it["task"] != "inv" or it["res"] != "720":
            continue
        oblique = it["cam"] != "top"
        for r in it["rows"]:
            sz = r["size_px"]
            szb = "<45px" if sz < 45 else "45-70px" if sz < 70 else ">=70px"
            keys = [f"dup={r['dup']}", f"stacked_top={r['stacked']}", f"under={r['is_under']}", f"touching={r['touching']}",
                    f"size={szb}", f"size={szb}|{it['cam']}", f"look_light={it['look']}_{it['light']}",
                    f"look_light_cam={it['look']}_{it['light']}_{it['cam']}", f"colour={r['color_gt']}",
                    f"colour_cam={r['color_gt']}_{it['cam']}", f"look_cam={it['look']}_{it['cam']}", f"light_cam={it['light']}_{it['cam']}"]
            for k in keys:
                f_ = fac[k]
                f_["n"] += 1
                f_["col"] += r["color_pred"] == r["color_gt"]
                if r["top_ok"]:
                    f_["top_n"] += 1
                    f_["top"] += r["top_pred"] == r["top_gt"]
                    f_["top96"] = f_.get("top96", 0) + (fix96(r["top_pred"]) == r["top_gt"])
            if r["top_ok"]:
                tp = r["top_pred"]
                if not (isinstance(tp, int) and 1 <= tp <= 6):
                    other_top[str(tp)] += 1
                if tp != r["top_gt"]:
                    kind = ("camera-facing side" if tp == r["front_gt"] else "bottom (hidden)" if tp == r["bottom"] else
                            "null/out of range" if not (isinstance(tp, int) and 1 <= tp <= 6) else "other side face")
                    top_err_kind["oblique" if oblique else "top"][kind] += 1
    M["factors"] = {k: {"n": v["n"], "colour_acc": round(v["col"] / v["n"], 4) if v["n"] else None, "top_n": v["top_n"],
                        "top_acc": round(v["top"] / v["top_n"], 4) if v["top_n"] else None,
                        "top_acc_96rule": round(v.get("top96", 0) / v["top_n"], 4) if v["top_n"] else None} for k, v in sorted(fac.items())}
    M["top_out_of_range_preds"] = dict(other_top)
    M["top_error_kinds"] = {k: dict(v) for k, v in top_err_kind.items()}
    if write:
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(M, f, indent=1)
        with open(os.path.join(out, "per_image.jsonl"), "w") as f:
            for it in inv_items + cnt_items + q_items:
                f.write(json.dumps(it) + "\n")
    return M, inv_items, cnt_items, q_items


def compare_runs(data, out_a, out_b):
    """same keys in two runs (e.g. batch 1 vs batch 8): per-die agreement of colour / top number on GT dice matched in
    both, per-image scene-perfect agreement, query outcome agreement, raw-text identity."""
    A = {r["key"]: r for r in load_predictions(out_a)}
    B = {r["key"]: r for r in load_predictions(out_b)}
    keys = sorted(set(A) & set(B))
    res = {"keys": len(keys), "raw_identical": 0, "dice": 0, "colour_agree": 0, "top_agree": 0, "top_n": 0,
           "top_acc_a": 0, "top_acc_b": 0, "images": 0, "perfect_agree": 0, "query": 0, "query_agree": 0, "count": 0, "count_agree": 0}
    for k in keys:
        a, b = A[k], B[k]
        res["raw_identical"] += a["raw"] == b["raw"]
        gt = json.load(open(os.path.join(data, a["scene"], "gt.json")))
        if a["task"] in ("inv", "multi", "inv_p2", "inv_up2"):
            ea, eb = eval_inventory(a, gt), eval_inventory(b, gt)
            ra = {r["gid"]: r for r in ea["rows"]}
            rb = {r["gid"]: r for r in eb["rows"]}
            for gid in set(ra) & set(rb):
                res["dice"] += 1
                res["colour_agree"] += ra[gid]["color_pred"] == rb[gid]["color_pred"]
                if ra[gid]["top_ok"]:
                    res["top_n"] += 1
                    res["top_agree"] += fix96(ra[gid]["top_pred"]) == fix96(rb[gid]["top_pred"])
                    res["top_acc_a"] += fix96(ra[gid]["top_pred"]) == ra[gid]["top_gt"]
                    res["top_acc_b"] += fix96(rb[gid]["top_pred"]) == rb[gid]["top_gt"]
            res["images"] += 1
            res["perfect_agree"] += ea["perfect96"] == eb["perfect96"]
        elif a["task"] == "query":
            res["query"] += 1
            res["query_agree"] += eval_query(a, gt)["outcome"] == eval_query(b, gt)["outcome"]
        elif a["task"] == "count":
            res["count"] += 1
            res["count_agree"] += a["parsed"]["counts"] == b["parsed"]["counts"]
    return res
