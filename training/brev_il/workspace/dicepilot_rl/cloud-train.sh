#!/bin/bash
set -eu
cd ~/workspace/dicepilot_rl
base="$HOME/workspace/dicepilot_b"
path=/mnt/HDD3/LY/dicepilot_groot_20261117
docker run -d --name dice-nft-cloud-train --restart unless-stopped --gpus device=0 --shm-size=8g -e HOME=/work -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_CACHE="$path/model_cache/hub" -e GROOT_PATCH_MISTRAL=1 -e NO_ALBUMENTATIONS_UPDATE=1 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/work/env:/work/code:/work/code/omega_src -v "$PWD:/rl" -v "$base:/work" -v "$base/base:$path:ro" dicepilot-b:runtime python3 -u /rl/train_nft.py --root /rl/kit
