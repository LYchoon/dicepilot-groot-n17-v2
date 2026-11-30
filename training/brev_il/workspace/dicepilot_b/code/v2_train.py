import argparse
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from v2_batches import samples
from v2_model import compute_losses, load_models


def train(output, microbatch, steps):
    if 64 % microbatch:
        raise ValueError("Microbatch must divide effective batch 64")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    rows = [r for r in json.loads(Path("episodes.json").read_text()) if r["split"] == "train"]
    by_source = [[r for r in rows if r["source"] == name] for name in ("l12", "rot", "l3")]
    policy, processor, heads, teachers = load_models(json.loads(Path("v2_statistics.json").read_text()))
    groups = [
        {"params": [p for p in policy.backbone.parameters() if p.requires_grad], "lr": 1e-5},
        {"params": [p for p in policy.action_head.parameters() if p.requires_grad] + list(heads.parameters()), "lr": 1e-4},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/500) *
                                             (.5+.5*math.cos(math.pi*max(0, s-500)/9500)))
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.pt"
    start = 0
    weights = None
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        missing, unexpected = policy.load_state_dict(ck["policy"], strict=False)
        if unexpected or any(k in missing for k,p in policy.named_parameters() if p.requires_grad):
            raise ValueError("Incomplete trainable policy checkpoint")
        heads.load_state_dict(ck["heads"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, weights = ck["step"], ck["weights"]
        rng.bit_generator.state = ck["sampler"]
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_rng"])
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck
    else:
        processor.save_pretrained(output / "processor")
    for step in range(start + 1, steps + 1):
        opt.zero_grad(set_to_none=True)
        logs = np.zeros(3)
        for _ in range(64 // microbatch):
            items = []
            while len(items) < microbatch:
                pool = by_source[rng.integers(3)]
                row = pool[rng.integers(len(pool))]
                times = rng.integers(row["length"], size=min(4, microbatch-len(items)))
                items.extend(samples(row, times, processor))
            rng.shuffle(items)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a,g,s,features = compute_losses(policy, processor, heads, teachers, items)
                if weights is None:
                    norms = [torch.autograd.grad(loss, features, retain_graph=True)[0].float().norm().item()
                             for loss in (a,g,s)]
                    if not all(np.isfinite(norms)) or min(norms) <= 0:
                        raise ValueError(f"Invalid gradient norms {norms}")
                    weights = [float(np.clip(.2*norms[0]/n, 1e-4, 1)) for n in norms[1:]]
                    print(json.dumps({"shared_gradient_norms": norms, "auxiliary_weights": weights}), flush=True)
                loss = a + weights[0]*g + weights[1]*s
            (loss * microbatch/64).backward()
            logs += [v.detach().float().item()*microbatch/64 for v in (a,g,s)]
        norm = torch.nn.utils.clip_grad_norm_([p for group in groups for p in group["params"]], 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 10 == 0:
            print(json.dumps(dict(step=step, action=logs[0], depth=logs[1], semantic=logs[2], gradient_norm=float(norm))), flush=True)
        if step % 1000 == 0 or step == steps:
            # Frozen parameters reconstruct exactly from the pinned NVIDIA base.
            named = {k:p.detach() for k,p in policy.named_parameters() if p.requires_grad}
            ck = dict(step=step, weights=weights, policy=named, heads=heads.state_dict(),
                      optimizer=opt.state_dict(), scheduler=sched.state_dict(), sampler=rng.bit_generator.state,
                      python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state())
            tmp = output / "last.tmp"
            torch.save(ck, tmp)
            os.replace(tmp, last)
            # A validation worker can read the policy-only candidate independently of training.
            candidate = output / f"candidate-{step}.pt"
            torch.save(named, candidate.with_suffix(".tmp"))
            os.replace(candidate.with_suffix(".tmp"), candidate)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--microbatch", default=8, type=int)
    ap.add_argument("--steps", default=10000, type=int)
    args = ap.parse_args()
    train(args.output, args.microbatch, args.steps)
