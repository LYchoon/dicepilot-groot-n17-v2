"""Parsers for the model answers (shared by scripts/validation/dice_vlm_smoke.py and dicepilot.perception.evaluate, which re-parses the stored
raw text so parser fixes apply to old predictions)."""
import json
import re

from .qwen3vl import bbox_of, parse_json, strip_fence, to_px

COLOURS = ("red", "yellow", "green", "blue")
_BBOX_RE = re.compile(r'"bbox_2d"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]')
_NULL_RE = re.compile(r'"bbox_2d"\s*:\s*null')


def norm_colour(c):
    c = str(c or "").strip().lower()
    for k in COLOURS:
        if k in c:
            return k
    return "other" if c else None


def norm_num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    s = "".join(ch for ch in str(v) if ch.isdigit())
    return int(s) if s else None


def parse_inventory(raw, w, h):
    obj = parse_json(raw)
    if isinstance(obj, dict):
        obj = obj["dice"] if isinstance(obj.get("dice"), list) else [obj]
    out = []
    for o in obj if isinstance(obj, list) else []:
        if not isinstance(o, dict):
            continue
        b = bbox_of(o)
        out.append({"color": norm_colour(o.get("color", o.get("colour"))), "top": norm_num(o.get("top")),
                    "front": norm_num(o.get("front")), "box": to_px(b, w, h), "box_raw": b})
    return {"dice": out, "json_ok": obj is not None}


def parse_compact(raw, w, h):
    obj = parse_json(raw)
    out = []
    for o in obj if isinstance(obj, list) else []:
        if isinstance(o, list) and len(o) >= 4 and all(isinstance(v, (int, float)) for v in o[2:4]):
            x, y = float(o[2]) * w / 1000, float(o[3]) * h / 1000
            out.append({"color": norm_colour(o[0]), "top": norm_num(o[1]), "front": None, "box": [x, y, x, y], "box_raw": o[2:4]})
        elif isinstance(o, dict):
            out += parse_inventory(json.dumps([o]), w, h)["dice"]
    return {"dice": out, "json_ok": obj is not None}


def parse_count(raw):
    obj = parse_json(raw)
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        obj = obj[0]
    if not isinstance(obj, dict):
        return {"counts": None}
    return {"counts": {c: norm_num(obj.get(c)) for c in COLOURS}}


def parse_ground(raw, w, h):
    """first "bbox_2d" box in the answer (the model sometimes repeats the key with several candidates, or adds a stray
    brace) -> px box; null / no box -> None. n_boxes = how many boxes it gave."""
    t = strip_fence(raw)
    boxes = [[float(v) for v in m.groups()] for m in _BBOX_RE.finditer(t)]
    if not boxes:
        obj = parse_json(raw)
        if isinstance(obj, list):
            obj = next((o for o in obj if isinstance(o, dict) and bbox_of(o) is not None), None)
        b = bbox_of(obj) if isinstance(obj, dict) else None
        boxes = [b] if b else []
    b = boxes[0] if boxes else None
    says_null = bool(_NULL_RE.search(t))
    if b is not None and (b[2] - b[0] <= 0 or b[3] - b[1] <= 0):
        b, says_null = None, True
    return {"box": to_px(b, w, h), "box_raw": b, "null": b is None, "says_null": says_null, "n_boxes": len(boxes)}
