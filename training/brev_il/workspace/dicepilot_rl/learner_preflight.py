"""Online paired-rollout DiffusionNFT for the native DicePilot flow readout."""
import argparse
import io
import json
import os
import time
from contextlib import ExitStack
from multiprocessing.connection import Client
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from gr00t.policy.gr00t_policy import Gr00tPolicy, MessageType, _rec_to_dtype

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, required=True)
p.add_argument("--step", type=int, default=10000)
p.add_argument("--smoke", action="store_true")
p.add_argument("--deadline", type=float, default=float("inf"))
args = p.parse_args()
work = Path(__file__).resolve().parent
torch.manual_seed(237)

def log(**fields):
    print(json.dumps(dict(time=time.time(), **fields)), flush=True)

def save(name, item):
    dest = work / name
    torch.save(item, dest.with_suffix(".tmp"))
    os.replace(dest.with_suffix(".tmp"), dest)
    if name == "best.pt":
        kit = args.root / "weights/nft-best.pt"
        torch.save(item, kit.with_suffix(".tmp"))
        os.replace(kit.with_suffix(".tmp"), kit)

policy = Gr00tPolicy("NEW_EMBODIMENT", str(args.root / "model"), device="cuda:0")
model = policy.model
weights = torch.load(args.root / "weights" / f"candidate-{args.step}.pt", mmap=True, weights_only=True)
assert "action_head.action_decoder.layer2.W" in weights
assert not model.load_state_dict(weights, strict=False).unexpected_keys
del weights
model.requires_grad_(False).eval()
head = model.action_head
head.num_inference_timesteps = 4
layer = head.action_decoder.layer2
category = policy.processor.embodiment_id_mapping[policy.embodiment_tag.value]
base_w = layer.W[category,:,:6].detach().float().clone()
base_b = layer.b[category,:6].detach().float().clone()
w, b = [torch.nn.Parameter(x.clone()) for x in (base_w, base_b)]
opt = torch.optim.AdamW([w,b], lr=2e-5, weight_decay=0.)

@torch.no_grad()
def install(weight, bias):
    layer.W[category,:,:6].copy_(weight)
    layer.b[category,:6].copy_(bias)

@torch.no_grad()
def action(obs, collect):
    state, cams, instructions = obs
    states = {"single_arm":state[:,None,:5], "gripper":state[:,None,5:]}
    items = []
    for i, task in enumerate(instructions):
        video = {k: np.asarray(Image.open(io.BytesIO(v[i])).convert("RGB"))[None] for k,v in cams.items()}
        row = {"video":video, "language":{policy.language_key:[task]}, "state":{k:v[i] for k,v in states.items()}}
        msg = policy._to_vla_step_data(row)
        items.append(policy.processor([{"type":MessageType.EPISODE_STEP.value,"content":msg}]))
    inputs = _rec_to_dtype(policy.collate_fn(items), dtype=torch.bfloat16)["inputs"]
    vi, ai = model.prepare_input(inputs)
    features = model.backbone(vi)
    def copy(x):
        return BatchFeature(data=dict(x))
    clean = head.get_action(copy(features),copy(ai))["action_pred"]
    cached = None
    if collect:
        data = copy(ai)
        data["action"] = clean
        if "action_mask" not in data:
            mask = torch.zeros_like(clean)
            mask[:,:16,:6] = 1
            data["action_mask"] = mask
        t = head.sample_time(len(state), clean.device, clean.dtype)
        seen = {}
        def capture(key):
            def hook(module, inputs):
                seen[key] = inputs[0]
            return hook
        with ExitStack() as ctx:
            ctx.enter_context(patch.object(head,"sample_time",return_value=t))
            ctx.enter_context(head.action_encoder.register_forward_pre_hook(capture("xt")))
            ctx.enter_context(layer.register_forward_pre_hook(capture("h")))
            head(copy(features),data)
        h = seen["h"][:,-clean.shape[1]:][:,:8]
        cached = [h.cpu(), seen["xt"][:,:8,:6].float().cpu(), clean[:,:8,:6].float().cpu(), t.float().cpu()]
    decoded = policy.processor.decode_action(clean.float().cpu().numpy(),policy.embodiment_tag,states)
    commands = np.concatenate([decoded["single_arm"],decoded["gripper"]],axis=-1)[:,:8]
    commands[:,:,:5] = commands[:,:,:5].clip(-100,100)
    commands[:,:,5] = commands[:,:,5].clip(0,100)
    return commands, cached


for name in ['last.pt','best.pt']:
    c=torch.load(work/name,weights_only=True,map_location='cpu')
    assert c['category']==category and c['base_step']==10000 and c['W'].shape==w.shape
    install(c['W'],c['b'])
    log(checkpoint=name,epoch=c['epoch'],steps=c['optimizer_steps'],success=c['success_rate'])
    if name=='last.pt':
        opt.load_state_dict(c['optimizer'])
        assert len(opt.state)==2
log(preflight='passed')
