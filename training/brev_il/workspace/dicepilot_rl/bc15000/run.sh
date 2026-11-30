#!/bin/bash
set -euo pipefail
cd ~/workspace/dicepilot_rl/bc15000
exec 9>run.lock
flock -n 9
rl=$(cd .. && pwd)
base="$HOME/workspace/dicepilot_b"
cache=/mnt/HDD3/LY/dicepilot_groot_20261117
args=(--rm --gpus device=0 --shm-size=12g -e HOME=/work -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_CACHE="$cache/model_cache/hub" -e GROOT_PATCH_MISTRAL=1 -e NO_ALBUMENTATIONS_UPDATE=1 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/work/env:/work/code:/work/code/omega_src -v "$rl:/rl" -v "$base:/work" -v "$base/base:$cache:ro" -w /work/code)
run(){ docker run "${args[@]}" dicepilot-b:runtime python3 -u "$@"; }
docker wait dice-nft-full-50
if ! test -s switch-to-nft.json; then
for step in 11000 12000 13000 14000 15000; do
    test ! -f "done-$step" || continue
    if ! test -s "weights/candidate-$step.pt"; then
        run /rl/bc15000/continue.py --output /rl/bc15000/weights --microbatch 8 --steps "$step"
    fi
    test -s "weights/candidate-$step.pt"
    if ! test -s "validation50-epoch-$step.json"; then
        if ! run /rl/bc15000/evaluate.py --step "$step" --root /rl/bc15000; then
            docker restart -t 5 dice-nft-production
            since=$(docker inspect -f '{{.State.StartedAt}}' dice-nft-production)
            until docker logs --since "$since" dice-nft-production 2>&1 | grep SIM_READY >/dev/null; do sleep 5; done
            run /rl/bc15000/evaluate.py --step "$step" --root /rl/bc15000
        fi
    fi
    run /rl/bc15000/retain.py "$step"
    touch "done-$step"
done

fi
step=15000
if test -s switch-to-nft.json; then
    step=$(python3 -c 'import json; print(json.load(open("switch-to-nft.json"))["step"])')
fi
test -s "weights/candidate-$step.pt"
echo "NFT_BASE_STEP=$step"
test -s nft/review-passed
docker run -d --name dice-nft-from-bc15000 --restart unless-stopped "${args[@]:1}" dicepilot-b:runtime python3 -u /rl/bc15000/nft/train_nft.py --full-head --validation50 --step "$step" --root /rl/bc15000
