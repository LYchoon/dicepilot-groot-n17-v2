"""Fixed stratified episode/seed pairs, evaluated four at a time."""
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch


def label(row):
    task = row["task"]
    if row["source"] == "rot":
        return "CW" if task["turn_deg"] < 0 else "CCW"
    return f"L{task['level']}" if task["level"] < 3 else task["scenario"]


def schedule(index):
    tasks = ["L1","L2","CW","CCW","S0","S1","S2","S4"]*5
    tasks += ["L1","L2","CW","CCW","S1","S2","S4","L1","L2","CW"]
    pools = {name:[r for r in index if r["split"]=="validation" and label(r)==name] for name in set(tasks)}
    cases = []
    for i,name in enumerate(tasks):
        seed = 905000+i
        pool = pools[name]
        row = pool.pop(int(np.random.default_rng(seed).integers(len(pool))))
        cases.append(dict(task=name,seed=seed,source=row["source"],episode=row["episode"],layout=row["layout"]))
    assert len({(c["source"],c["episode"]) for c in cases})==50
    return cases


def evaluate(action, rpc, folder, epoch):
    cases = schedule(json.loads(Path("/work/code/episodes.json").read_text()))
    results = []
    start = time.monotonic()
    for i in range(0,len(cases),4):
        batch_start = time.monotonic()
        batch = cases[i:i+4]
        padded = batch+[batch[-1]]*(4-len(batch))
        obs,labels = rpc("reset",("validation",padded,0))
        assert labels == [c["task"] for c in padded]
        generators = [torch.Generator(device="cuda").manual_seed(c["seed"]) for c in padded]
        randn = torch.randn
        def episode_noise(*args,**kw):
            shape = kw.get("size")
            if shape is None or len(shape)!=3 or shape[0]!=4 or "generator" in kw:
                return randn(*args,**kw)
            return torch.stack([randn(size=shape[1:],dtype=kw["dtype"],device=kw["device"],generator=g)
                                for g in generators])
        done = np.zeros(4,bool)
        completion = np.zeros(4)
        ticks = np.zeros(4,int)
        while not done[:len(batch)].all():
            with patch.object(torch,"randn",episode_noise):
                commands,_ = action(obs,False)
            obs,_,done,win,dt = rpc("step",commands)
            ticks += dt
            completion[done & (completion==0)] = time.monotonic()-batch_start
        results.extend(dict(**case,won=bool(win[j]),ticks=int(ticks[j]),seconds=round(completion[j],1))
                       for j,case in enumerate(batch))
        print(json.dumps(dict(validation_epoch=epoch,completed=len(results),total=50,
                              elapsed_s=round(time.monotonic()-start,1))),flush=True)
    summary = dict(epoch=epoch,successes=sum(r["won"] for r in results),n=len(results),
                   seconds=round(time.monotonic()-start,1),cases=results)
    target=folder/f"validation50-epoch-{epoch}.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    temp.replace(target)
    print(json.dumps({k:v for k,v in summary.items() if k!="cases"}),flush=True)
    return summary["successes"]/len(results)
