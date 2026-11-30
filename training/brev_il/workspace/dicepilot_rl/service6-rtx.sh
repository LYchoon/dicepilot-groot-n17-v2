cd ~/workspace/dicepilot_rl
mkdir -p run
chmod 700 run
docker run --name dice-nft-isaac6-rtx -d --no-healthcheck --restart unless-stopped --entrypoint /bin/bash --user 0:0 -e HOME=/root -e OMNI_KIT_ALLOW_ROOT=1 -v "$PWD/kit6-cache:/root/.cache" -v "$PWD/lab23-src/isaaclab:/workspace/isaaclab/source/isaaclab:ro" -v "$PWD/lab23-apps6:/workspace/isaaclab/apps:ro" --gpus all --shm-size=6g -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all -e PYTHONPATH=/rl/src -e DICEPILOT_ASSET_ROOT=/rl/usd/source/sim_to_real_so101/assets/usd -v "$PWD:/rl" -v "$PWD/camera-probe:/rl/run" -v "$HOME/workspace/dicepilot_b/code/data:/data:ro" -v "$HOME/workspace/dicepilot_b/code/episodes.json:/data_index.json:ro" nvcr.io/nvidia/isaac-lab:3.0.0-beta2 /rl/sim6-launch
