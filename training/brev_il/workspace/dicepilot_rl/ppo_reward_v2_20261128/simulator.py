"""Private local Isaac Lab environment worker for online DicePilot rollouts."""
import argparse
from collections import defaultdict
import json
import os
import io
from PIL import Image
from multiprocessing.connection import Listener
from pathlib import Path
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
import torch
from dicepilot.data.units import lerobot_to_rad
from dicepilot.scene.env import DicePilotEnv
from dicepilot.scene.lab_scene import DicePilotScene
from dicepilot.scene.spec import SceneSpec
from dicepilot.tasks import Task
from rewards import components, VERSION


def group(row):
    task = row["task"]
    if row["source"] == "rot":
        return "CW" if task["turn_deg"] < 0 else "CCW"
    return f"L{task['level']}" if task["level"] < 3 else task["scenario"]


def main():
    diagnostic_marker=Path('/rl/ppo_reward_v2_20261128/diagnostic_request.json')
    diagnostic=None
    if diagnostic_marker.exists():
        request=json.loads(diagnostic_marker.read_text())
        diagnostic=open(request['output'],'a',buffering=1)
    count = args.count
    scene = DicePilotScene(SceneSpec(), num_envs=count, n_dice=5, cams=["side","wrist"],
                           device=args.device, materials=["wood"]*count)
    Path("/rl/ppo_reward_v2_20261128/runtime_calibration.json").write_text(json.dumps({k:scene.camera_info(k) for k in scene.cam_names}))
    keys = ("/rtx/rendermode","/rtx/post/aa/op","/rtx-transient/post/aa/limitedOps","/rtx-transient/dldenoiser/enabled","/rtx/directLighting/sampledLighting/denoisingTechnique","/rtx/directLighting/sampledLighting/samplesPerPixel","/rtx/ambientOcclusion/enabled")
    print("EFFECTIVE_RENDER", {k:scene.sim.get_setting(k) for k in keys},flush=True)
    env = DicePilotEnv(scene, seed=42, randomize=True)
    raw = {}
    tables = defaultdict(lambda: defaultdict(list))
    for source in ("l12","rot","l3"):
        records = Path(f"/data/{source}/dicepilot/episodes.jsonl").read_text().splitlines()
        raw[source] = {r["episode_index"]:r for r in map(json.loads,records)}
    for row in json.loads(Path("/data_index.json").read_text()):
        # S5 is a no-target scenario; S6 needs a separately injected disturbance.
        if group(row) in ("S5","S6"):
            continue
        tables[row["split"]][group(row)].append(raw[row["source"]][row["episode"]])
    groups = ["L1","L2","CW","CCW","S0","S1","S2","S4"]
    def obs():
        o=env.observe()
        if diagnostic is not None and request.get('video_seeds'):
            for i,case in enumerate(cases or []):
                if case['seed'] not in request['video_seeds']: continue
                folder=Path(request['video_dir'])/f"{case['task']}-{case['seed']}"
                folder.mkdir(parents=True,exist_ok=True)
                frame=folder/f"{int(ticks[i]):06d}.jpg"
                if not frame.exists():
                    views=[Image.fromarray(o['images'][k][i]).resize((640,480)) for k in ['side','wrist']]
                    combined=Image.new('RGB',(1280,480))
                    combined.paste(views[0],(0,0));combined.paste(views[1],(640,0))
                    combined.save(frame,quality=85)

        images = {}
        for name, frames in o["images"].items():
            images[name] = []
            for frame in frames:
                out = io.BytesIO()
                Image.fromarray(frame).save(out, format="JPEG", quality=95)
                images[name].append(out.getvalue())
        return (o["state"],images,[env.instructions[i]["text"] for i in range(count)])
    def potential(i, report):
        task=env.tasks[i]
        pos=scene.die_pos().cpu().numpy()[i,task.target]
        quat=scene.die_quat().cpu().numpy()[i,task.target]
        grip=scene.grip_point().cpu().numpy()[i]
        return components(env.spec,task,pos,quat,env.quat0[i,task.target],grip)["phi"]
    run=Path("/rl/ppo_reward_v2_20261128/run")
    run.mkdir(parents=True,exist_ok=True)
    addr=run/"env.sock"
    addr.unlink(missing_ok=True)
    with Listener(str(addr),family="AF_UNIX") as server:
        print("REWARD_VERSION",VERSION,flush=True)
        print("SIM_READY",count,flush=True)
        while True:
            with server.accept() as conn:
                try:
                    while True:
                        method,arg=conn.recv()
                        if method=="reset":
                            split,seed,index=arg
                            cases = seed if isinstance(seed,list) else None
                            rng=np.random.default_rng(cases[0]["seed"] if cases else seed)
                            env.rng=rng
                            samples,dr,labels,limits={},{},[],[]
                            for i in range(count):
                                if split == "train" and i % 2:
                                    samples[i], dr[i] = samples[i-1], dr[i-1]
                                    labels.append(labels[-1])
                                    limits.append(limits[-1])
                                    continue
                                offset = i // 2 if split == "train" else i
                                label=cases[i]["task"] if cases else groups[(index+offset)%len(groups)]
                                pool=tables["train" if split=="seen" else split][label]
                                if cases:
                                    assert split in ("validation","seen")
                                    rec=next(r for r in pool if r["episode_index"]==cases[i]["episode"])
                                    assert rec is raw[cases[i]["source"]][cases[i]["episode"]]
                                else:
                                    rec=pool[int(rng.integers(len(pool)))]
                                task=Task(**rec["task"])
                                if split=="train" and label in ("L1","L2","S0","S1","S2","S4") and rng.random()<.5:
                                    sample=env.sample(task.level,scenario=task.scenario)
                                else:
                                    sample=task,rec["layout"],rec["instruction"]
                                samples[i]=sample
                                dr[i]=rec["randomisation"]
                                labels.append(label)
                                limits.append(max(600,min(1500,2*rec["length"])))
                            env.reset(samples=samples,dr_values=dr)
                            streak=np.zeros(count,int)
                            done=np.zeros(count,bool)
                            won=np.zeros(count,bool)
                            ticks=np.zeros(count,int)
                            phi=np.array([potential(i,env.check(i)) for i in range(count)])
                            conn.send((obs(),labels))
                        elif method=="step":
                            actions=np.asarray(arg,dtype=np.float32)
                            assert actions.shape==(count,8,6) and np.isfinite(actions).all()
                            before=ticks.copy()
                            previous=phi.copy()
                            fresh=np.zeros(count,bool)
                            for t in range(8):
                                if done.all():break
                                target=actions[:,t].copy()
                                if done.any():
                                    from dicepilot.data.units import rad_to_lerobot
                                    target[done]=rad_to_lerobot(scene.q().cpu().numpy())[done]
                                scene.tick(torch.as_tensor(lerobot_to_rad(target),dtype=torch.float32),render=t==7)
                                env._speed.append((scene.die_vel().norm(dim=-1).cpu().numpy(),scene.die_ang_vel().norm(dim=-1).cpu().numpy()))
                                for i in np.flatnonzero(~done):
                                    ticks[i]+=1
                                    report=env.check(i)
                                    if diagnostic is not None and cases is not None:
                                        diagnostic.write(json.dumps(dict(case=cases[i],tick=int(ticks[i]),report=report))+'\n')
                                    streak[i]=streak[i]+1 if report["success"] else 0
                                    if streak[i]>=15 or ticks[i]>=limits[i] or t==7:
                                        phi[i]=0. if streak[i]>=15 else potential(i,report)
                                    if streak[i]>=15 or ticks[i]>=limits[i]:
                                        done[i]=True
                                        won[i]=fresh[i]=streak[i]>=15
                            reward=(phi-previous)+5.*fresh-.00025*(ticks-before)
                            assert np.isfinite(reward).all()
                            conn.send((obs(),reward,done.copy(),won.copy(),ticks-before))
                        elif method=="close":
                            conn.send(True)
                            return
                        else:raise ValueError(method)
                except (EOFError,ConnectionResetError,BrokenPipeError):
                    pass


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    os._exit(1)
app.close()
