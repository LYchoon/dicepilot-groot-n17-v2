"""Collect up to the saved task quotas, then audit without collecting more."""
import json
from pathlib import Path
import subprocess
import time

root = Path("/aug/recovery")
kinds = ["l2", "s1", "s2", "s4", "l1", "cw", "ccw"]
quota_path = root / "quota.json"
quotas = json.loads(quota_path.read_text())["quotas"]
assert sum(quotas.values()) == 50, "User capped recovery collection at 50"
state_path = root / "campaign_state.json"
run = json.loads(state_path.read_text())["next_run"] if state_path.exists() else 0
while True:
    remaining = False
    for index, kind in enumerate(kinds):
        target = root / kind
        metadata = target / "dataset/dicepilot/episodes.jsonl"
        count = len(metadata.read_text().splitlines()) if metadata.exists() else 0
        if count >= quotas[kind]:
            continue
        remaining = True
        while (root / "PAUSE").exists():
            (root / "PAUSED_READY").touch()
            time.sleep(5)
        (root / "PAUSED_READY").unlink(missing_ok=True)
        wanted = min(5, quotas[kind] - count)
        seed = 29000000 + run * 1000 + index * 100
        run += 1
        temporary = root / "campaign_state.tmp"
        temporary.write_text(json.dumps({"next_run": run}))
        temporary.replace(state_path)
        command = ["/workspace/isaaclab/_isaac_sim/python.sh", "-u", "/aug/recovery_collect.py",
                   "--headless", "--device", "cpu", "--kind", kind, "--episodes", str(wanted),
                   "--attempts", "25", "--seed", str(seed), "--root", str(target),
                   "--kit_args=--/renderer/multiGpu/enabled=false --/persistent/rtx/modes/rt/enabled=true --/persistent/rtx/modes/rt2/enabled=false --/rtx/rendermode=RaytracedLighting"]
        print("RECOVERY_START", kind, count, quotas[kind], seed, time.time(), flush=True)
        with (root / (kind + ".log")).open("a") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{kind}: collector exited {result.returncode}")
        print("RECOVERY_BATCH", kind, (target / "summary.json").read_text(), flush=True)
    if not remaining:
        break
(root / "COLLECTION_COMPLETE").write_text(json.dumps({"count": sum(quotas.values()), "time": time.time()}))
(root / "PAUSE").touch()
for kind in kinds:
    with (root / ("check_" + kind + ".log")).open("w") as log:
        subprocess.run(["/workspace/isaaclab/_isaac_sim/python.sh", "/aug/check_dataset.py",
                        "--root", str(root / kind / "dataset"), "--sheets", "0"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
subprocess.run(["/workspace/isaaclab/_isaac_sim/python.sh", "-u", "/aug/audit_recovery.py"], check=True)
print("RECOVERY_ALL_COMPLETE", flush=True)

