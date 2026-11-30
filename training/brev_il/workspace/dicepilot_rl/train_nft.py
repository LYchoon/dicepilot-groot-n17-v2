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

conn = Client(str(work / "remote-env.sock"),family="AF_UNIX")
def rpc(method, arg):
    if time.time() >= args.deadline:
        raise SystemExit("Deadline reached")
    conn.send((method,arg))
    if not conn.poll(min(200,max(1,args.deadline-time.time()))):
        raise TimeoutError(method)
    return conn.recv()

def rollout(train, seed, offset):
    start = time.monotonic()
    torch.manual_seed(seed)
    obs, labels = rpc("reset",("train" if train else "validation",seed,offset))
    done = np.zeros(len(labels),bool)
    returns = np.zeros(len(labels))
    rows = []
    ticks = 0
    while not done.all():
        commands, data = action(obs,train)
        active = np.flatnonzero(~done)
        obs, reward, done, won, elapsed = rpc("step",commands)
        if train:
            rows.extend((i,*[v[i] for v in data]) for i in active)
        returns += reward
        ticks += int(elapsed.sum())
        if args.smoke:
            break
    log(split="train" if train else "validation",tasks=labels,wins=won.tolist(),returns=returns.tolist(),
        ticks=ticks,seconds=round(time.monotonic()-start,1))
    return rows, returns, won, ticks

def update(rows, returns):
    adv = np.zeros_like(returns)
    for i in range(0,len(returns),2):
        pair = returns[i:i+2]
        adv[i:i+2] = (pair-pair.mean())/max(.05,pair.std())
    old_w, old_b = w.detach().clone(), b.detach().clone()
    losses = []
    for idx in torch.randperm(len(rows)).split(16):
        group,h,xt,clean,t = zip(*(rows[i] for i in idx))
        h,xt,clean,t = [torch.stack(x).cuda().float() for x in (h,xt,clean,t)]
        r = torch.as_tensor(.5+.5*adv[list(group)],device=w.device,dtype=w.dtype)
        old, new, ref = h@old_w+old_b, h@w+b, h@base_w+base_b
        beta = .5
        def error(v):
            delta = xt+(1-t[:,None,None])*v-clean
            return delta.square().mean((1,2))/delta.detach().abs().mean((1,2)).clamp_min(1e-5)
        diff = beta*(new-old)
        loss = (r*error(old+diff)+(1-r)*error(old-diff)).mean()/beta + .01*(new-ref).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite NFT loss")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w,b],1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    log(nft_loss=np.mean(losses),updates=len(losses),weight_change=(w.detach()-old_w).abs().max().item())
    return len(losses)

def validation():
    wins = []
    for i in (0,4):
        wins.extend(rollout(False,18370+i,i)[2].tolist())
    return sum(wins)/len(wins)

epoch = steps = ticks = 0
best = -1.
def record(score):
    return dict(W=w.detach().cpu(),b=b.detach().cpu(),category=category,base_step=args.step,
                epoch=epoch,optimizer_steps=steps,train_env_steps=ticks,success_rate=score)
if args.smoke:
    rows, returns, _, _ = rollout(True,121,0)
    update(rows,returns)
    log(smoke="passed")
else:
    last = work / "last.pt"
    if last.exists():
        c = torch.load(last,weights_only=True)
        assert c["base_step"] == args.step
        with torch.no_grad():
            w.copy_(c["W"]); b.copy_(c["b"])
        opt.load_state_dict(c["optimizer"])
        epoch,steps,ticks,best = c["epoch"],c["optimizer_steps"],c["train_env_steps"],c["best"]
        log(resumed_epoch=epoch, optimizer_steps=steps, best=best)
    else:
        best = validation()
        save("best.pt",record(best))
        log(baseline=best,epoch=0)
    while time.time() < args.deadline and not (work / "ACCEPTANCE_STOP").exists():
        install(w,b)
        rows, returns, _, count = rollout(True,52000+epoch,(2*epoch)%8)
        steps += update(rows,returns)
        ticks += count
        epoch += 1
        save("last.pt",dict(**record(None),optimizer=opt.state_dict(),best=best))
        if epoch % 4 == 0:
            install(w,b)
            score = validation()
            if score > best:
                best = score
                save("best.pt",record(score))
            save("last.pt",dict(**record(score),optimizer=opt.state_dict(),best=best))
            log(epoch=epoch,latest=score,best=best)
