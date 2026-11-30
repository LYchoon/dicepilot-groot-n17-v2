#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
slot=${1:?logical environment number 0 to 3}
[[ "$slot" =~ ^[0-3]$ ]]
name="dice-nft-slot-$slot"
mkdir -p "camera-$slot" kit6-cache
chmod 700 "camera-$slot"
if docker inspect "$name" > /dev/null 2>&1; then docker start "$name"; exit; fi
img='nvcr.io/nvidia/isaac-lab@sha256:970621075d00059c309f847fa835709de3fa634537407a7009c586c97893d218'
docker run --name "$name" -d --no-healthcheck --restart unless-stopped --entrypoint /bin/bash  --user 0:0 -e HOME=/root -e OMNI_KIT_ALLOW_ROOT=1 -v "$PWD/kit6-cache:/root/.cache"  -v "$PWD/lab23-src/isaaclab:/workspace/isaaclab/source/isaaclab:ro"  -v "$PWD/lab23-apps6:/workspace/isaaclab/apps:ro"  -v "$PWD/rt1-context.py:/workspace/isaaclab/source/isaaclab/isaaclab/sim/simulation_context.py:ro"  --gpus all --shm-size=6g -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all  -e DICE_SLOT="$slot" -e PYTHONPATH=/rl/src -e DICEPILOT_ASSET_ROOT=/rl/usd/source/sim_to_real_so101/assets/usd  -v "$PWD:/rl" -v "$PWD/camera-$slot:/rl/run" -v "$HOME/workspace/dicepilot_b/code/data:/data:ro"  -v "$HOME/workspace/dicepilot_b/code/episodes.json:/data_index.json:ro" "$img" /rl/sim6-slot-launch
