"""Two-stage dice reading: SAM 3 text prompt ("die") finds the dice -> one square crop per detection -> Qwen3-VL reads
colour + top number per crop (all crops of an image in one batched generate()). Output has the same shape as the
single-prompt inventory ({"dice": [{color, top, front, box}]}) so dicepilot.perception.evaluate scores it the same way.
"""
import time

import numpy as np
from PIL import Image

from .qwen3vl import parse_json

P_CROP = ("The image is a close-up of one small die (a cube about 3 cm wide) on a table, cut out of a larger photo. "
          "The die is red, yellow, green or blue and has a white number from 1 to 6 on each face (the 6 has a line under it). "
          "Look at the die in the centre of the image. What is its colour, and which number is on its top face "
          "(the face pointing up)? Output only JSON: {\"color\": \"<red|yellow|green|blue>\", \"top\": <1-6>}.")


def nms(dets, iou_thr=0.6):
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        b = d["box_xyxy"]
        ok = True
        for k in keep:
            c = k["box_xyxy"]
            ix = max(0.0, min(b[2], c[2]) - max(b[0], c[0]))
            iy = max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
            inter = ix * iy
            u = (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - inter
            if u > 0 and inter / u > iou_thr:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


def square_crop(img, box, pad=0.35, out=336):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * (1 + pad) / 2
    return img.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s))).resize((out, out), Image.BICUBIC)


class TwoStage:
    def __init__(self, vl, seg, prompt="die", thresh=0.4):
        self.vl, self.seg, self.prompt, self.thresh = vl, seg, prompt, thresh

    def run(self, img_path, max_new_tokens=40):
        import torch
        img = Image.open(img_path).convert("RGB")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dets = self.seg.segment_text(np.asarray(img), self.prompt, score_thresh=self.thresh)
        dets = nms(dets)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        boxes = [[float(v) for v in d["box_xyxy"]] for d in dets]
        crops = [square_crop(img, b) for b in boxes]
        raws = self.vl.chat_batch([[c] for c in crops], [P_CROP] * len(crops), max_new_tokens) if crops else []
        t2 = time.perf_counter()
        dice = []
        for b, r, d in zip(boxes, raws, dets):
            o = parse_json(r)
            if isinstance(o, list):
                o = o[0] if o and isinstance(o[0], dict) else {}
            o = o if isinstance(o, dict) else {}
            col = str(o.get("color", o.get("colour", "")) or "").lower()
            col = next((c for c in ("red", "yellow", "green", "blue") if c in col), col or None)
            top = o.get("top")
            try:
                top = int(top)
            except Exception:
                top = None
            dice.append({"color": col, "top": top, "front": None, "box": b, "score": round(d["score"], 3)})
        timing = {"t_sam": round(t1 - t0, 4), "t_vlm": round(t2 - t1, 4), "t_total": round(t2 - t0, 4), "n_crops": len(crops),
                  **({k: v for k, v in self.vl.last.items() if k in ("t_first", "t_decode", "n_in", "n_out")} if crops else {})}
        return {"dice": dice, "json_ok": True}, raws, timing
