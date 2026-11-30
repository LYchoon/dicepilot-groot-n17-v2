"""Figures for docs/reports/Dice_VLM_Perception_Smoke_v0.1.md (matplotlib / PIL, light background, English labels).

Palette: dataviz reference slots (validated: blue #2a78d6 = wood, orange #eb6834 = plastic), sequential blue ramp for
the confusion matrices, text in ink colours, values printed on bars (relief for low-contrast fills).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
LOOK_C = {"wood": "#2a78d6", "plastic": "#eb6834"}
BLUES = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CAMS = ("top", "front", "side", "wrist")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def accuracy_by_view(M, path, task="inv", suffix=""):
    metrics = [("recall", "Dice found (recall)"), ("colour_acc", "Colour correct"), ("top_acc", "Top number, raw"),
               ("top_acc_96rule", "Top number, 9 read as 6"), ("scene_perfect_96rule", "Whole image correct (9 as 6)")]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharey=True)
    fig.patch.set_facecolor(SURF)
    x = np.arange(len(CAMS))
    for ax, (k, title) in zip(axes, metrics):
        _style(ax)
        for j, look in enumerate(("wood", "plastic")):
            vals = [M["inventory"].get(f"{task}|{c}{suffix}|{look}", {}).get(k) for c in CAMS]
            vals = [np.nan if v is None else v for v in vals]
            bars = ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, color=LOOK_C[look], label=look, edgecolor=SURF, linewidth=1.5)
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v * 100:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x, CAMS)
        ax.set_ylim(0, 1.1)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("fraction", color=INK2, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)


def confusion(M, path):
    cams = M["confusion"]["top_by_cam"]
    top_cam = np.array(cams.get("top", np.zeros((6, 8))), float)
    obl = sum(np.array(cams[c], float) for c in ("front", "side") if c in cams)
    col = np.array(M["confusion"]["colour"], float)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [8, 8, 5]})
    fig.patch.set_facecolor(SURF)
    nums = [str(i) for i in range(1, 7)]
    for ax, C, xl, yl, title in ((axes[0], top_cam, M["confusion"]["top_cols"], nums, "Top number, top camera"),
                                 (axes[1], obl, M["confusion"]["top_cols"], nums, "Top number, front + side cameras"),
                                 (axes[2], col, M["confusion"]["colour_cols"], list(M["confusion"]["colour_cols"][:4]), "Colour, all cameras")):
        R = C / np.maximum(C.sum(1, keepdims=True), 1)
        ax.imshow(R, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                if C[i, j]:
                    ax.text(j, i, f"{int(C[i, j])}", ha="center", va="center", fontsize=8.5, color="white" if R[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(xl)), ["9/other" if x == "other" and "Top" in title else x for x in xl], fontsize=9, color=INK2)
        ax.set_yticks(range(len(yl)), yl, fontsize=9, color=INK2)
        ax.set_xlabel("predicted", color=INK2, fontsize=9)
        ax.set_ylabel("ground truth", color=INK2, fontsize=9)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)


def latency(M, path, tag_filter=None, title="Median wall-clock per call"):
    rows = []
    for k, v in M["latency"].items():
        name, tag = k.split("|", 1)
        if tag_filter is not None and tag != tag_filter:
            continue
        if v:
            rows.append((name, v))
    if not rows:
        return
    rows.sort(key=lambda r: r[1]["total_med_s"])
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(rows) + 1.2))
    fig.patch.set_facecolor(SURF)
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    y = np.arange(len(rows))
    first = [r[1].get("first_token_med_s", r[1].get("sam_med_s", 0.0)) for r in rows]
    dec = [r[1].get("decode_med_s", r[1].get("vlm_med_s", 0.0)) for r in rows]
    ax.barh(y, first, 0.6, color="#86b6ef", label="prefill to first token (two-stage: SAM 3)", edgecolor=SURF)
    ax.barh(y, dec, 0.6, left=first, color="#2a78d6", label="decode (two-stage: batched crop reads)", edgecolor=SURF)
    for i, (name, v) in enumerate(rows):
        ax.plot([v["total_p90_s"]], [i], marker="|", ms=12, color=INK)
        extra = f"{v['n_out_med']:.0f} tok out" if "n_out_med" in v else f"{v.get('crops_med', 0):.0f} crops"
        ax.text(v["total_p90_s"] + 0.3, i, f"{v['total_med_s']:.1f} s (p90 {v['total_p90_s']:.1f}), {extra}",
                va="center", fontsize=8, color=INK2)
    nice = {"inv": "inventory, 1 view", "inv_c": "inventory, compact", "query": "query (one box)", "count": "count",
            "two": "two-stage: SAM 3 + crop reads", "multi:tf": "multi-view top+front", "multi:tfs": "multi-view top+front+side"}
    ax.set_yticks(y, [nice.get(r[0], r[0]) for r in rows], fontsize=9)
    ax.set_xlabel("seconds (median; tick = p90)", color=INK2, fontsize=9)
    ax.set_xlim(0, max(r[1]["total_p90_s"] for r in rows) * 1.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)


def _font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


def render_examples(data, scenes_views, path, tile_w=480):
    """rows of (scene, [views], label)"""
    tiles = []
    for sc, views, label in scenes_views:
        row = []
        for v in views:
            im = Image.open(os.path.join(data, sc, f"{v}.png")).convert("RGB")
            im = im.resize((tile_w, int(tile_w * im.height / im.width)), Image.LANCZOS)
            dr = ImageDraw.Draw(im)
            t = f"{label} | {v}"
            dr.rectangle([0, 0, 9 * len(t) + 10, 22], fill=(255, 255, 255))
            dr.text((5, 3), t, fill=(11, 11, 11), font=_font(14))
            row.append(im)
        tiles.append(row)
    W = max(sum(t.width for t in r) for r in tiles) + 4 * (max(len(r) for r in tiles) - 1)
    H = sum(max(t.height for t in r) for r in tiles) + 4 * (len(tiles) - 1)
    out = Image.new("RGB", (W, H), (252, 252, 251))
    y = 0
    for r in tiles:
        x = 0
        for t in r:
            out.paste(t, (x, y))
            x += t.width + 4
        y += max(t.height for t in r) + 4
    out.save(path)


def die_error_crops(data, inv_items, path, field="top", n=30, cols=6, cell=150, filt=None):
    """grid of per-die crops where `field` was misread (single-view 720p inventory): GT vs prediction under each crop."""
    errs = []
    for it in inv_items:
        if it["task"] != "inv" or it["res"] != "720" or (filt and not filt(it)):
            continue
        for r in it["rows"]:
            if field == "top" and r["top_ok"] and r["top_pred"] != r["top_gt"]:
                errs.append((it, r, f"GT top {r['top_gt']} -> {r['top_pred']}"))
            elif field == "colour" and r["color_pred"] != r["color_gt"]:
                errs.append((it, r, f"GT {r['color_gt']} -> {r['color_pred']}"))
            elif field == "front" and r["front_ok"] and r["front_pred"] is not None and r["front_pred"] != r["front_gt"]:
                errs.append((it, r, f"GT front {r['front_gt']} -> {r['front_pred']}"))
    rng = np.random.default_rng(0)
    if len(errs) > n:
        errs = [errs[i] for i in sorted(rng.choice(len(errs), n, replace=False))]
    if not errs:
        return 0
    rows = (len(errs) + cols - 1) // cols
    out = Image.new("RGB", (cols * cell, rows * (cell + 34)), (252, 252, 251))
    for k, (it, r, txt) in enumerate(errs):
        im = Image.open(os.path.join(data, it["scene"], f"{it['view']}.png")).convert("RGB")
        b = r["gt_box"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        s = max(b[2] - b[0], b[3] - b[1]) * 0.75 + 6
        crop = im.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s))).resize((cell, cell), Image.LANCZOS)
        x, y = (k % cols) * cell, (k // cols) * (cell + 34)
        out.paste(crop, (x, y))
        dr = ImageDraw.Draw(out)
        dr.text((x + 4, y + cell + 2), txt, fill=(208, 59, 59), font=_font(12))
        dr.text((x + 4, y + cell + 17), f"{it['scene']} {it['view']}", fill=(82, 81, 78), font=_font(10))
    out.save(path)
    return len(errs)


def scene_failures(data, inv_items, path, k=4, crop_pad=40, scale=1.6, filt=None):
    """worst k single-view 720p inventories: GT (green, colour+top) vs prediction (magenta), misses / false positives."""
    cand = [it for it in inv_items if it["task"] == "inv" and it["res"] == "720" and (filt is None or filt(it))]
    score = lambda it: it["n_fn"] * 2 + it["n_fp"] * 2 + sum(r["color_pred"] != r["color_gt"] for r in it["rows"]) + \
        sum(r["top_ok"] and r["top_pred"] != r["top_gt"] for r in it["rows"])  # noqa: E731
    cand.sort(key=lambda it: -score(it))
    panels = []
    for it in cand[:k]:
        gt = json.load(open(os.path.join(data, it["scene"], "gt.json")))
        im = Image.open(os.path.join(data, it["scene"], f"{it['view']}.png")).convert("RGB")
        vd = gt["views"][it["view"]]["dice"]
        boxes = [d["bbox_vis"] or d["bbox_proj"] for d in vd if d["vis_px"] > 0]
        x0 = max(0, min(b[0] for b in boxes) - crop_pad)
        y0 = max(0, min(b[1] for b in boxes) - crop_pad)
        x1 = min(im.width, max(b[2] for b in boxes) + crop_pad)
        y1 = min(im.height, max(b[3] for b in boxes) + crop_pad)
        im = im.crop((int(x0), int(y0), int(x1), int(y1)))
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        dr = ImageDraw.Draw(im)
        f = _font(13)
        T = lambda b: [(b[0] - x0) * scale, (b[1] - y0) * scale, (b[2] - x0) * scale, (b[3] - y0) * scale]  # noqa: E731
        for r in it["rows"]:
            ok = r["color_pred"] == r["color_gt"] and (not r["top_ok"] or r["top_pred"] == r["top_gt"])
            g = T(r["gt_box"])
            dr.rectangle(g, outline=(12, 163, 12) if ok else (208, 59, 59), width=2)
            lab = f"{r['color_gt'][0].upper()}{r['top_gt']}" + ("" if ok else f">{(r['color_pred'] or '?')[0].upper()}{r['top_pred']}")
            dr.text((g[0], g[3] + 1), lab, fill=(12, 120, 12) if ok else (208, 59, 59), font=f)
        for m in it["misses"]:
            g = T(m["bbox"])
            dr.rectangle(g, outline=(250, 150, 0), width=3)
            dr.text((g[0], g[3] + 1), f"MISS {m['color'][0].upper()}{m['top']}", fill=(200, 110, 0), font=f)
        for p in it["fps"]:
            if p["box"]:
                g = T(p["box"])
                dr.rectangle(g, outline=(150, 60, 200), width=2)
                dr.text((g[0], g[1] - 15), f"FP {(p['color'] or '?')[0].upper()}{p['top']}", fill=(150, 60, 200), font=f)
        hdr = Image.new("RGB", (im.width, 22), (252, 252, 251))
        ImageDraw.Draw(hdr).text((4, 3), f"{it['scene']} | {it['view']} | {gt['kind']}, {gt['light']} | miss {it['n_fn']} FP {it['n_fp']}",
                                 fill=(11, 11, 11), font=_font(13))
        pan = Image.new("RGB", (im.width, im.height + 22), (252, 252, 251))
        pan.paste(hdr, (0, 0))
        pan.paste(im, (0, 22))
        panels.append(pan)
    if not panels:
        return
    cols = 2
    rows = (len(panels) + 1) // 2
    cw = max(p.width for p in panels)
    rh = [max(p.height for p in panels[i * 2:i * 2 + 2]) for i in range(rows)]
    out = Image.new("RGB", (cw * cols + 6, sum(rh) + 6 * rows), (252, 252, 251))
    y = 0
    for i in range(rows):
        for j, p in enumerate(panels[i * 2:i * 2 + 2]):
            out.paste(p, (j * (cw + 6), y))
        y += rh[i] + 6
    out.save(path)


METHOD_C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # dataviz reference slots 1-4 (adjacent pairs validated)


def method_compare(series, path, metric="top_acc", title="Top number correct (readable top faces), single image"):
    """series: [(label, {cam: value or None})] -> grouped bars per camera."""
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    fig.patch.set_facecolor(SURF)
    _style(ax)
    x = np.arange(len(CAMS))
    n = len(series)
    wbar = 0.8 / n
    for j, (label, vals) in enumerate(series):
        v = [np.nan if vals.get(c) is None else vals[c] for c in CAMS]
        bars = ax.bar(x + (j - (n - 1) / 2) * wbar, v, wbar * 0.92, color=METHOD_C[j % 4], label=label, edgecolor=SURF, linewidth=1.2)
        for b, val in zip(bars, v):
            if not np.isnan(val):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val * 100:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, CAMS)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("fraction", color=INK2, fontsize=9)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)


def make_report_figures(data, out, figdir, M, inv_items, extra_runs=()):
    """the figures referenced by docs/reports/Dice_VLM_Perception_Smoke_v0.1.md. extra_runs: [(label, metrics, task)] for the
    method comparison (each entry adds one series, top-number accuracy with the 9->6 rule per camera)."""
    os.makedirs(figdir, exist_ok=True)
    accuracy_by_view(M, os.path.join(figdir, "vlm_accuracy_by_view.png"))
    confusion(M, os.path.join(figdir, "vlm_confusion.png"))
    die_error_crops(data, inv_items, os.path.join(figdir, "vlm_fail_top_number_oblique.png"), field="top", n=24,
                    filt=lambda it: it["cam"] != "top")
    die_error_crops(data, inv_items, os.path.join(figdir, "vlm_fail_top_number_topview.png"), field="top", n=12,
                    filt=lambda it: it["cam"] == "top")
    die_error_crops(data, inv_items, os.path.join(figdir, "vlm_fail_front_number.png"), field="front", n=18)
    scene_failures(data, inv_items, os.path.join(figdir, "vlm_fail_scenes.png"), k=4)
    series = []
    for label, m, task in extra_runs:
        vals = {}
        for c in CAMS:
            g = m["inventory"].get(f"{task}|{c}")
            vals[c] = g.get("top_acc_96rule") if g else None
        series.append((label, vals))
    if series:
        method_compare(series, os.path.join(figdir, "vlm_method_compare.png"),
                       title="Top number correct (readable top faces, 9 counted as 6), by camera and method")
