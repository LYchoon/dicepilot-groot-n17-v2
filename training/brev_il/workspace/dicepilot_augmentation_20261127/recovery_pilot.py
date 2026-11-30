import subprocess,json,time
from pathlib import Path
root=Path("/aug/recovery")
for i,kind in enumerate(["l2","s1","s2","s4","l1","cw","ccw"]):
    target=root/("calibrated_"+kind)
    command=["/workspace/isaaclab/_isaac_sim/python.sh","-u","/aug/recovery_collect.py",
        "--headless","--device","cpu","--kind",kind,"--episodes","1","--attempts","20",
        "--seed",str(2813000+i*10000),"--root",str(target),
        "--kit_args=--/renderer/multiGpu/enabled=false --/persistent/rtx/modes/rt/enabled=true --/persistent/rtx/modes/rt2/enabled=false --/rtx/rendermode=RaytracedLighting"]
    print("PILOT_START",kind,time.time(),flush=True)
    with (root/("calibrated_"+kind+".log")).open("w") as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{kind} failed with {result.returncode}")
    print("PILOT_DONE",kind,(target/"summary.json").read_text(),flush=True)
print("PILOT_COMPLETE",flush=True)
