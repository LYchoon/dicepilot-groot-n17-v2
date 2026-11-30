#!/bin/bash
set -eu
cd ~/workspace/dicepilot_rl
test -f rendering-verified
exec 8>migration.lock
flock -n 8 || exit 1
python3 - <<'PY'
from pathlib import Path
import json
results=json.loads(Path("bc_results/results.json").read_text())
for split in ("test","validation","seen"):
    assert len([r for r in results if r["split"]==split])==8
events=[json.loads(s) for s in Path("parity.log").read_text().splitlines() if s.startswith("{")]
assert any("brev_starting_best" in e for e in events)
PY
bash cloud-train.sh
