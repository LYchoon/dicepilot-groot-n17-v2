import json, subprocess, time
from pathlib import Path
root = Path("/aug")
jobs = [
 ("l1", "1:1", 300, "90,-90"),
 ("l2", "2a:0.6,2b:0.4", 300, "90,-90"),
 ("cw", "r:1", 300, "-90"),
 ("ccw", "r:1", 300, "90"),
 ("s0", "S0:1", 200, "90,-90"),
 ("s1", "S1:1", 200, "90,-90"),
 ("s2", "S2:1", 200, "90,-90"),
 ("s4", "S4:1", 200, "90,-90"),
]
(root/"campaign.json").write_text(json.dumps({"target_successes":2000,"jobs":jobs,"task_note":"L3 slot top/front pose, no stacking; no S6 injected actions","source":"webber robotic_challenge collector with train split filtering","seed_base":2712000},indent=2))
queue = [(i, name, mix, min(limit, total), turn)
         for limit in [1] + list(range(25, 301, 25))
         for i, (name, mix, total, turn) in enumerate(jobs) if limit <= total or limit == 1]
for i,name,mix,total,turn in queue:
    target=root/name
    metadata=target/"dicepilot/episodes.jsonl"
    count=len(metadata.read_text().splitlines()) if metadata.exists() else 0
    if count>=total:
        continue
    command=["/workspace/isaaclab/_isaac_sim/python.sh","-u","/aug/collect_demos.py",
        "--headless","--device","cpu","--episodes",str(total-count),"--max_batches","10000",
        "--num_envs","1","--cams","side,wrist","--materials","wood","--lang","mix",
        "--seed",str(2712000+i*10000+count),"--root",str(target),"--mix",mix,
        "--n_present","1:0.15,2:0.2,3:0.25,5:0.4","--rot_turns="+turn,
        "--log","/aug/logs","--tag",name,"--sheets","2",
        "--kit_args=--/renderer/multiGpu/enabled=false --/persistent/rtx/modes/rt/enabled=true --/persistent/rtx/modes/rt2/enabled=false --/rtx/rendermode=RaytracedLighting"]
    print("START",name,count,total,time.time(),flush=True)
    with (root/(name+".log")).open("a") as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}")
    count=len(metadata.read_text().splitlines()) if metadata.exists() else 0
    if count<total:
        raise RuntimeError(f"{name}: only {count}/{total} accepted")
    print("DONE",name,count,time.time(),flush=True)
print("ALL_COMPLETE",flush=True)
