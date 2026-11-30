"""SAM 3.1 distractor masking as a small ZMQ service (round 2, "mask" arm). Runs on the host in envs/vision; the
policy server (envs/policy, dicepilot.policy.zmq_policy --mask_port) calls it for every side-view frame.

  reset {"dice_px": (M, 2) pixel positions of all dice at the start, "target": index}   -> {"ok": True}
  mask  {"image": uint8 (480, 640, 3) RGB}  -> {"image": uint8 (240, 320, 3), "ms", "detections", "painted", ...}

The masking itself is dicepilot.perception.distractor_mask.DistractorMasker, the class that also wrote the masked
training frames (scripts/data/mask_side_view.py).

  source envs/vision_activate.sh; vision_pick_gpu
  ZMQ_POLICY_TOKEN=<same as the policy server> python -m dicepilot.perception.mask_server --port 5658
"""
import argparse
import os
import time

import numpy as np

from dicepilot.perception.distractor_mask import DistractorMasker, half
from dicepilot.perception.sam3_wrapper import Sam3Segmenter
from dicepilot.policy.zmq_policy import PolicyServer


class MaskService:
    def __init__(self, version="sam3.1"):
        self.masker = DistractorMasker(Sam3Segmenter("cuda", version=version))
        self.first = False

    def reset(self, dice_px, target):
        self.masker.reset(np.asarray(dice_px, float), int(target))
        self.first = True
        return {"ok": True}

    def mask(self, image):
        t = time.perf_counter()
        full, _, info = self.masker(np.ascontiguousarray(image))
        ms = (time.perf_counter() - t) * 1e3
        if self.first:      # how well the projected start positions agree with what SAM sees
            print(f"[mask_server] first frame: {info}", flush=True)
            self.first = False
        return {"image": half(full), "ms": round(ms, 1), **info}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5658)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--version", default="sam3.1")
    a = ap.parse_args()
    svc = MaskService(a.version)
    srv = PolicyServer(host=a.host, port=a.port, token=os.environ.get("ZMQ_POLICY_TOKEN"))
    srv.register("reset", svc.reset)
    srv.register("mask", svc.mask)
    srv.run()


if __name__ == "__main__":
    main()
